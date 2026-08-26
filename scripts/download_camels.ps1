# Parallel chunked download of the CAMELS snapshot using curl Range requests.
$root = "D:\my_projects\Laniakea-HMMP"
Set-Location $root
$url = "https://users.flatironinstitute.org/~camels/Sims/IllustrisTNG/L25n256/CV/CV_14/snapshot_014.hdf5"
$total = 1787841739
$chunks = 8
$step = [math]::Ceiling($total / $chunks)

$jobs = @()
for ($i = 0; $i -lt $chunks; $i++) {
    $start = $i * $step
    $end = [math]::Min(($i + 1) * $step - 1, $total - 1)
    $out = "data_cache\chunk_$i.bin"
    Write-Output "chunk $i : bytes $start - $end  -> $out"
    # Start curl in background; Range header is inclusive end.
    Start-Process -FilePath "curl.exe" -ArgumentList @(
        "-s", "-L",
        "-H", "Range: bytes=$start-$end",
        "-o", $out,
        $url
    ) -WindowStyle Hidden
    $jobs += $i
}
Write-Output "已启动 $chunks 个分块下载进程,等待完成..."
# Wait for all chunk files to reach expected size (or curl processes to finish).
$done = $false
while (-not $done) {
    Start-Sleep -Seconds 5
    $complete = $true
    for ($i = 0; $i -lt $chunks; $i++) {
        $start = $i * $step
        $end = [math]::Min(($i + 1) * $step - 1, $total - 1)
        $expected = $end - $start + 1
        $f = "data_cache\chunk_$i.bin"
        if (Test-Path $f) {
            $sz = (Get-Item $f).Length
            if ($sz -lt $expected) { $complete = $false }
        } else { $complete = $false }
    }
    if ($complete) { $done = $true }
}
Write-Output "所有分块下载完成,合并..."
# Concatenate chunks in order -> final file.
$outFinal = "data_cache\snapshot_014.hdf5"
New-Item -ItemType Directory -Force -Path "data_cache" | Out-Null
$fs = [System.IO.File]::Create($outFinal)
$sw = New-Object System.IO.StreamWriter
$sw.Close()
$fs.Close()
# Use copy /b to concatenate exactly in order.
cmd /c "copy /b data_cache\chunk_0.bin + data_cache\chunk_1.bin + data_cache\chunk_2.bin + data_cache\chunk_3.bin + data_cache\chunk_4.bin + data_cache\chunk_5.bin + data_cache\chunk_6.bin + data_cache\chunk_7.bin data_cache\snapshot_014.hdf5" | Out-Null
$final = (Get-Item $outFinal).Length
Write-Output "合并完成, 最终大小: $final bytes (目标 $total)"
# Verify exact size.
if ($final -eq $total) { Write-Output "SIZE OK - 完整快照已就绪" } else { Write-Output "SIZE MISMATCH - 需要检查" }
