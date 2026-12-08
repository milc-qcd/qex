## Exact integer-valued sums catch array-pointer shuffles and stale reductions.
import qex
import backend/accel
proc main() =
  qexInit()
  for count in [1,17,64,513,4096]:
    # Keep full work groups while varying the number of contributing sites.
    let launchCount = 256*((count+255) div 256)
    var five = newGpuSum[array[5,float]](launchCount)
    var two = newGpuSum[array[2,float]](launchCount)
    for repetition in 0..<3:
      onGpu(launchCount):
        var a: array[5,float]
        var b: array[2,float]
        for i in gpuRange(count):
          let x = i.float
          a[0] += 1.0
          a[1] += x
          a[2] += x*x
          a[3] += (if i mod 2 == 0: 1.0 else: -1.0)
          a[4] += repetition.float + 2.0*x
          b[0] += 2.0*(x+1.0)
          b[1] += 1.0
        five.reduce(a)
        two.reduce(b)
      let n = count.float
      let expected = [n,n*(n-1.0)/2.0,n*(n-1.0)*(2.0*n-1.0)/6.0,
                      (count mod 2).float,repetition.float*n+n*(n-1.0)]
      let expectedTwo = [n*(n+1.0),n]
      for k in 0..<5:
        doAssert five.value[k] == expected[k], $count & " component " & $k & ": " & $five.value
      for k in 0..<2:
        doAssert two.value[k] == expectedTwo[k], $count & " component " & $k & ": " & $two.value
    five.freeGpuSum()
    two.freeGpuSum()
  echo "PASS: two/five-component device sums, varying group sizes and repeated reductions"
  qexFinalize()

main()
