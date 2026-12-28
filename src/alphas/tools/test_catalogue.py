import contextlib
import io
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import catalogue as c


class CatalogueTests(unittest.TestCase):
    def test_metadata_change_and_identical_rewrite_do_not_read_payload(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root, 'run_1.log')
            contents = b'ACC: 1\n s] Total time (Init - Finalize): 7 s\n'
            log.write_bytes(contents)

            def record(cached=None, digest=None):
                return c.read_batch((root, 0, [(log.name, cached, digest)]))[0]

            with patch.object(c, 'lustre_data_version', return_value=120):
                _, cached, _, _ = record()
            log.chmod(log.stat().st_mode ^ 0o010)
            # The implementation may open a descriptor for a Lustre ioctl.
            # Guard the payload read itself, including reads to hash bytes.
            class MetadataOnly:
                def __enter__(self):
                    self.stream = open(log, 'rb')
                    return self

                def __exit__(self, *args):
                    self.stream.close()

                def fileno(self):
                    return self.stream.fileno()

                def read(self):
                    raise AssertionError('read unchanged log bytes')

            with patch.object(c, 'open', return_value=MetadataOnly()):
                with patch.object(c, 'lustre_data_version', return_value=120):
                    self.assertIsNone(record(cached)[2])
                log.write_bytes(contents)
                with patch.object(c, 'lustre_data_version', return_value=121):
                    with self.assertRaisesRegex(OSError, 'cannot verify'):
                        record(cached)
                    self.assertIsNone(record(cached, hashlib.sha256(contents).hexdigest())[2])

    def test_incremental_updates_match_clean_rebuild(self):
        with tempfile.TemporaryDirectory() as root, patch.object(c, 'CPATH', root):
            ensemble = 'f4l16t32b200m000_HYP_pppa'
            directory = Path(root, '16.16.16.32', ensemble)
            directory.mkdir(parents=True)
            info = directory / (ensemble + '.json')
            info.write_text('{"dH": "override"}')
            output = Path(root, 'hmc', ensemble + '-info.json')
            cache = Path(root, 'index')
            footer = ' s] Total time (Init - Finalize): 7 s\n'
            first, partial, bad, deleted = [directory / f'{ensemble}_{i}.log' for i in (1, 3, 4, 5)]
            first.write_text('ACC: 1\n' + footer)
            partial.write_text('ACC: 3\n')
            bad.write_text('ACC: bad\n' + footer)
            deleted.write_text('ACC: 5\n' + footer)

            hashes = {}

            def run(expected_reads, cache_dir=cache, queue=None):
                with contextlib.redirect_stdout(io.StringIO()) as messages, patch.object(
                    c, 'parse_log', wraps=c.parse_log
                ) as parse:
                    c.write_catalogue('16.16.16.32', '200', '000', 'HYP_pppa',
                                      None, 1, queue, cache_dir, hashes if cache_dir else None)
                self.assertEqual(parse.call_count, expected_reads)
                return output.read_bytes(), messages.getvalue()

            run(4)
            old_stat = output.stat()
            self.assertIn(f'Problem reading {ensemble}_4.log', run(0)[1])
            self.assertEqual(old_stat.st_mtime_ns, output.stat().st_mtime_ns)
            self.assertEqual(old_stat.st_ino, output.stat().st_ino)

            info.write_text('{}')
            self.assertEqual(json.loads(run(0)[0])['dH'], [1, 5])
            old_stat = first.stat()
            first.write_text('ACC: 9\n' + footer)  # Same size, restored mtime.
            os.utime(first, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
            partial.write_text(partial.read_text() + footer)
            deleted.unlink()
            (directory / f'{ensemble}_2.log').write_text('REJ: 2\n' + footer)
            with self.assertRaisesRegex(OSError, 'cannot verify'):
                run(0)
            hashes[str(first)] = hashlib.sha256(first.read_bytes()).hexdigest()
            payload, _ = run(3)
            self.assertEqual(json.loads(payload)['dH'], [9, 2, 3])
            self.assertEqual(payload, run(4, cache_dir=Path(root, 'clean-before-cut'))[0])

            first.chmod(first.stat().st_mode ^ 0o010)
            self.assertEqual(run(0)[0], payload)
            (directory / 'cut').write_text('2')
            self.assertEqual(run(0)[0], run(4, cache_dir=Path(root, 'clean-after-cut'))[0])
            # Verify index metadata and the saved payload independently.
            index, = cache.glob('*.idx')
            packed = index.read_bytes()
            index.write_bytes(bytes([packed[0] ^ 1]) + packed[1:])
            with self.assertRaisesRegex(ValueError, 'index checksum mismatch'):
                run(0)
            index.write_bytes(packed)
            good = output.read_bytes()
            output.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'saved catalogue checksum mismatch'):
                run(0)
            output.write_bytes(good)
            self.assertTrue(json.loads(run(0, queue=ensemble)[0])['running'])

    def test_unreadable_changed_log_preserves_last_publication(self):
        with tempfile.TemporaryDirectory() as root, patch.object(c, 'CPATH', root):
            ensemble = 'f4l16t32b200m000_HYP_pppa'
            directory = Path(root, '16.16.16.32', ensemble)
            directory.mkdir(parents=True)
            source = directory / f'{ensemble}_1.log'
            source.write_text('ACC: 1\n s] Total time (Init - Finalize): 1 s\n')
            cache = Path(root, 'index')
            args = ('16.16.16.32', '200', '000', 'HYP_pppa', None, 1, None, cache)
            with contextlib.redirect_stdout(io.StringIO()):
                c.write_catalogue(*args)
            output = Path(root, 'hmc', ensemble + '-info.json')
            index, = cache.glob('*.idx')
            original = [f.read_bytes() for f in (index, output)]
            source.write_text('REJ: 2.0\n s] Total time (Init - Finalize): 1 s\n')
            with patch.object(c, 'open', side_effect=PermissionError(str(source))):
                with self.assertRaises(PermissionError):
                    c.write_catalogue(*args)
            self.assertEqual([f.read_bytes() for f in (index, output)], original)
            with contextlib.redirect_stdout(io.StringIO()):
                c.write_catalogue(*args)
            self.assertEqual(json.loads(output.read_bytes())['dH'], [2])

    def test_fermion_window_and_reset(self):
        from collections import defaultdict
        data = defaultdict(list)
        c.READCG = False
        c.LOCAL_DATA = {}
        c.LAYOUT = 2
        # Heatbath solves must not shift the alternating force solves.
        lines = '''stagSolve: 7
stagSolve: 8
stagSolve: 90
kinetic: 1 gauge: 2 fermion: 3
stagSolve: 10
stagSolve: 100
stagSolve: 20
stagSolve: 200
kinetic: 4 gauge: 6 fermion: 8
stagSolve: 9
stagSolve: 10
stagSolve: 99
kinetic: 4 gauge: 6 fermion: 8
stagSolve: 30
stagSolve: 300
kinetic: 5 gauge: 7 fermion: 9'''
        for line in lines.splitlines():
            c.complicated_measurements(data, line.split())
        self.assertEqual(data[c.FCGKEY], [150, 300])
        self.assertEqual(data['kinetic-action-change'], [3, 1])

    def test_incomplete_dataset_and_bad_file_rollback(self):
        with tempfile.TemporaryDirectory() as root:
            ensemble = 'f4l16t32b200m000_HYP_pppa'
            directory = Path(root, '16.16.16.32', ensemble)
            directory.mkdir(parents=True)
            complete = '''kinetic: 1 gauge: 2 fermion: 3
stagSolve: 10
stagSolve: 100
kinetic: 4 gauge: 5 fermion: 6
ACC: 0.1
 s] Total time (Init - Finalize): 1 s
'''
            (directory / (ensemble + '_10.log')).write_text(complete)
            (directory / (ensemble + '_20.log')).write_text(
                complete + 'ACC: broken\n')
            (directory / (ensemble + '_30.log')).write_text(
                'kinetic: 1 gauge: 2 fermion: 3\nstagSolve:')
            with patch.object(c, 'CPATH', root), patch.object(
                c.subprocess, 'run', side_effect=FileNotFoundError()
            ), contextlib.redirect_stdout(io.StringIO()):
                with patch.object(c, 'default_cache_dir', return_value=Path(root, 'index')):
                    c.catalogue('16.16.16.32', '200', '000', 'HYP_pppa')
            data = json.loads(Path(root, 'hmc', ensemble + '-info.json').read_text())
            self.assertEqual(data[c.FCGKEY], [100])
            self.assertEqual(data['acceptance'], [1])
            self.assertIsNone(data['running'])

    def test_parallel_cli_preserves_log_order_cuts_and_warnings(self):
        script = Path(c.__file__).resolve()
        with tempfile.TemporaryDirectory() as root:
            ensemble = 'f4l16t32b200m000_HYP_pppa'
            directory = Path(root, '16.16.16.32', ensemble)
            directory.mkdir(parents=True)
            test_index = c.default_cache_dir() / c.index_name([directory], Path(root, 'hmc', ensemble + '-info.json'))
            self.addCleanup(test_index.unlink, missing_ok=True)
            (directory / 'cut').write_text('12\n')
            (directory / (ensemble + '.json')).write_text('{"stream": "A"}')
            footer = ' s] Total time (Init - Finalize): 7 s\n'
            for config in reversed(range(25)):
                content = (
                    f'starting configuration: {config - 1}\n'
                    'kinetic: 1 gauge: 2 fermion: 3\n'
                    'kinetic: 4 gauge: 5 fermion: 6\n'
                    f'ACC: {config}\n' + footer
                )
                (directory / f'{ensemble}_{config}.log').write_text(content)
            # Reject each entire corrupt log. Incomplete logs are silent.
            (directory / f'{ensemble}_30.log').write_text('ACC: 1\n' + footer + 'ACC: broken')
            (directory / f'{ensemble}_31.log').write_text(footer + '\x00')
            (directory / f'{ensemble}_32.log').write_text('ACC: broken')
            out = Path(root, 'hmc', ensemble + '-info.json')

            def run(*args):
                result = subprocess.run(
                    [sys.executable, script, *args], cwd=root,
                    capture_output=True, text=True, check=True,
                    env={**os.environ, 'PATH': '', 'TMPDIR': root, 'SLURM_CPUS_PER_TASK': '1'},
                )
                return out.read_bytes(), result.stdout

            payload, messages = run()
            warm, status = run('-j', '4')
            self.assertEqual(warm, payload)
            self.assertIn('28 logs reused', status)
            data = json.loads(payload)
            self.assertEqual(data['dH'], list(range(25)))
            self.assertEqual(data['cut'], [1] * 13 + [0] * 12)
            self.assertEqual(data['per-file-cut'], [1] * 14 + [0] * 11)
            self.assertEqual(data['stream'], 'A')
            self.assertEqual(messages.splitlines()[:-1], [
                f'Warning: Problem reading {ensemble}_30.log',
                f'Warning: Problem reading {ensemble}_31.log',
            ])
            changed = directory / f'{ensemble}_4.log'
            raw = changed.read_bytes().replace(b'ACC: 4', b'REJ: 4')
            changed.write_bytes(raw)
            Path(root, 'SHA256SUMS').write_text(
                f'{hashlib.sha256(raw).hexdigest()}  {changed.relative_to(root)}\n'
            )
            updated, status = run()
            self.assertIn('27 reused, 1 read', status)
            self.assertEqual(json.loads(updated)['acceptance'][4], 0)


    def test_merged_trees_forks_and_checks(self):
        footer = ' s] Total time (Init - Finalize): 7 s\n'
        legacy = '{"fermion": {"integrator": "2MN", "steps": 65}, "gauge": {"integrator": "2MN", "steps": 3}}'
        chain = ('{"fermion": {"levels": [{"integrator": "4MN2F1GV", "steps": 11, "factors": '
                 '[{"masses": [0.0025, 0.1]}, {"masses": [0.1, 0.4]}, {"masses": [0.4]}]}]}, '
                 '"gauge": {"integrator": "4MN2F1GV", "steps": 5}}')

        def log(dh, solves, setting=legacy, runs=1):
            body = ''.join(f'stagSolve: {s} its\n' for s in solves)
            one = (f'JSON input: {setting}\nnumber of trajectories: 1\n'
                   'stagSolve: 999\nkinetic: 1 gauge: 2 fermion: 3\n' + body +
                   'kinetic: 4 gauge: 5 fermion: 6\n' + f'ACC: {dh}\n')
            return one * runs + footer

        with tempfile.TemporaryDirectory() as root:
            lq, br, out = Path(root, 'lq'), Path(root, 'br'), Path(root, 'out')
            parent = 'f4l32t64b700m00025_HISQ_pppa'
            fork = parent + '-b'
            for tree, name in ((lq, parent), (br, parent), (br, fork)):
                Path(tree, '32.32.32.64', name).mkdir(parents=True)
            p_lq, p_br, f_br = (Path(lq, '32.32.32.64', parent), Path(br, '32.32.32.64', parent),
                                Path(br, '32.32.32.64', fork))
            (p_lq / 'cut').write_text('10\n')
            (p_lq / f'{parent}_10.log').write_text(log(1, [35, 2000]))
            (p_lq / f'{parent}_20.log').write_text(log(2, [35, 2000])[:-len(footer)])  # copied mid-run
            (p_br / f'{parent}_20.log').write_text(log(2, [36, 2100]))
            (p_br / f'{parent}_30.log').write_text(log(3, [35, 2000], runs=2))  # two runs in one log
            (p_br / f'{parent}_gaugeflow_40.log').write_text(log(4, [1, 1]))
            (p_br / (parent + '.json')).write_text('{"from": "br"}')
            (f_br / f'{fork}_10.log').write_text(log(5, [2600, 128, 36, 2400, 130, 36], setting=chain))

            def run(stream):
                with contextlib.redirect_stdout(io.StringIO()) as messages:
                    c.write_catalogue('32.32.32.64', '700', '00025', 'HISQ_pppa', None, 1, None,
                                      Path(root, 'index'), {}, stream=stream,
                                      roots=[str(lq), str(br)], output_dir=out)
                return json.loads(Path(out, f'{parent}{stream}-info.json').read_text()), messages.getvalue()

            data, messages = run('')
            self.assertEqual(data['dH'], [1, 2])  # 20 from the finished copy; 30 rejected; no flow log
            self.assertEqual(data['cut'], [1, 0])
            self.assertEqual(data[c.FCGKEY], [2000, 2100])
            self.assertEqual(data[c.HCGKEY], [35, 36])
            self.assertEqual(data['fermion-steps'], [65, 65])
            self.assertEqual(data['from'], 'br')
            self.assertEqual(data['thermalization-cut'], 10)
            self.assertEqual(sorted(data['log-sources'].values()), [1, 2])  # logs taken, rejected ones included
            self.assertIn(f'{parent}_30.log', messages)

            data, messages = run('-b')
            self.assertEqual(data[c.FCGKEY], [2500])
            self.assertEqual(data[c.MCGKEY], [129])
            self.assertEqual(data[c.HCGKEY], [36])
            self.assertEqual(data['fermion-integrator'], ['4MN2F1GV'])
            self.assertEqual(data['cut'], [1])  # a fork without a cut file
            self.assertIsNone(data['thermalization-cut'])
            self.assertIn('no thermalization cut', messages)
            (f_br / 'cut').write_text('0\n')
            self.assertEqual(run('-b')[0]['cut'], [0])


if __name__ == '__main__':
    unittest.main()
