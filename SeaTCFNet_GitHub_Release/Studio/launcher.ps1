Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$runtime = Join-Path $root '.runtime'
$privatePy = Join-Path $runtime 'python.exe'
$py = $privatePy
$log = Join-Path $root 'install.log'
$form = New-Object Windows.Forms.Form
$form.Text = 'SeaTCFNet Studio'
$form.Size = New-Object Drawing.Size(610,240)
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$label = New-Object Windows.Forms.Label
$label.Text = 'Preparing application / 正在准备应用'
$label.Location = New-Object Drawing.Point(24,24)
$label.Size = New-Object Drawing.Size(550,45)
$form.Controls.Add($label)
$bar = New-Object Windows.Forms.ProgressBar
$bar.Location = New-Object Drawing.Point(24,84)
$bar.Size = New-Object Drawing.Size(550,24)
$form.Controls.Add($bar)
$detail = New-Object Windows.Forms.Label
$detail.Location = New-Object Drawing.Point(24,125)
$detail.Size = New-Object Drawing.Size(550,60)
$detail.Text = $runtime
$form.Controls.Add($detail)
function Step([int]$value,[string]$message) {
    $bar.Value = $value
    $label.Text = $message
    [Windows.Forms.Application]::DoEvents()
}
function Test-CompatiblePython([string]$candidate) {
    if (-not $candidate -or -not (Test-Path -LiteralPath $candidate)) { return $false }
    try {
        $check = & $candidate -c "import sys,torch,torchvision,numpy,PIL,skimage; assert sys.version_info >= (3,10); print(torch.__version__)" 2>$null
        return ($LASTEXITCODE -eq 0 -and $check)
    } catch { return $false }
}
function Find-CompatiblePython {
    $candidates = New-Object Collections.Generic.List[string]
    if ($env:CONDA_PREFIX) { $candidates.Add((Join-Path $env:CONDA_PREFIX 'python.exe')) }
    try { Get-Command python.exe -All -ErrorAction Stop | ForEach-Object { $candidates.Add($_.Source) } } catch {}
    try { & py.exe -0p 2>$null | ForEach-Object { if ($_ -match '([A-Za-z]:\\[^\r\n]*python\.exe)') { $candidates.Add($matches[1].Trim()) } } } catch {}
    foreach ($base in @((Join-Path $env:USERPROFILE 'anaconda3\envs'),(Join-Path $env:USERPROFILE 'miniconda3\envs'),'D:\anaconda\envs')) {
        if (Test-Path $base) { Get-ChildItem $base -Directory -ErrorAction SilentlyContinue | ForEach-Object { $candidates.Add((Join-Path $_.FullName 'python.exe')) } }
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if ((Resolve-Path $candidate -ErrorAction SilentlyContinue).Path -ne (Resolve-Path $privatePy -ErrorAction SilentlyContinue).Path -and (Test-CompatiblePython $candidate)) { return $candidate }
    }
    return $null
}
function Download([string]$url,[string]$file) {
    $request = [Net.HttpWebRequest]::Create($url)
    $request.Timeout = 600000
    $response = $request.GetResponse()
    $total = $response.ContentLength
    $input = $response.GetResponseStream()
    $output = [IO.File]::Create($file)
    try {
        $buffer = New-Object byte[] 65536
        $received = 0L
        while (($count = $input.Read($buffer,0,$buffer.Length)) -gt 0) {
            $output.Write($buffer,0,$count); $received += $count
            $detail.Text = if ($total -gt 0) { 'Downloaded / 已下载: {0:N1} / {1:N1} MB' -f ($received/1MB),($total/1MB) } else { 'Downloaded / 已下载: {0:N1} MB' -f ($received/1MB) }
            [Windows.Forms.Application]::DoEvents()
        }
    } finally { $output.Dispose(); $input.Dispose(); $response.Dispose() }
}
function Install-Runtime {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    New-Item -ItemType Directory -Path $runtime -Force | Out-Null
    Step 5 'Downloading private Python / 下载私有 Python'
    $zip = Join-Path $runtime 'python.zip'
    Download 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip' $zip
    Step 20 'Extracting private Python / 解压私有 Python'
    Expand-Archive -LiteralPath $zip -DestinationPath $runtime -Force
    [IO.File]::WriteAllText((Join-Path $runtime 'python311._pth'),"python311.zip`r`n.`r`nLib\site-packages`r`nimport site`r`n",[Text.Encoding]::ASCII)
    Step 25 'Downloading package installer / 下载依赖安装程序'
    Download 'https://bootstrap.pypa.io/get-pip.py' (Join-Path $runtime 'get-pip.py')
    Step 35 'Installing dependencies / 正在安装依赖'
    $process = Start-Process $py -ArgumentList @('-u',('"'+(Join-Path $root 'bootstrap.py')+'"')) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError ($log+'.err')
    while (-not $process.HasExited) {
        if (Test-Path $log) {
            $match = Get-Content $log -Tail 12 -ErrorAction SilentlyContinue | Select-String '^PROGRESS:(\d+):(.*)$' | Select-Object -Last 1
            if ($match) { Step ([int]$match.Matches[0].Groups[1].Value) $match.Matches[0].Groups[2].Value }
        }
        [Windows.Forms.Application]::DoEvents(); Start-Sleep -Milliseconds 300
    }
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) { throw "Dependency installation failed. See $log.err" }
}
function Start-Studio {
    Step 98 'Starting service / 启动检测服务'
    $listener = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Loopback,0)
    $listener.Start(); $port = $listener.LocalEndpoint.Port; $listener.Stop()
    $address = 'http://127.0.0.1:' + $port
    Start-Process $py -ArgumentList @('-u',('"'+(Join-Path $root 'app\app.py')+'"'),'--port',$port) -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root 'server.log') -RedirectStandardError (Join-Path $root 'server.err')
    $ready = $false
    for ($i=0; $i -lt 120; $i++) {
        try { $health = Invoke-RestMethod ($address+'/api/health') -TimeoutSec 1; if ($health.root -eq $root) { $ready=$true; break } } catch {}
        [Windows.Forms.Application]::DoEvents(); Start-Sleep -Milliseconds 500
    }
    if (-not $ready) { throw 'Service failed to start. Please inspect server.err.' }
    Step 100 'Ready / 启动完成'
    Start-Process $address
}
$timer = New-Object Windows.Forms.Timer
$timer.Interval = 150
$timer.Add_Tick({
    $timer.Stop()
    try {
        if (Test-CompatiblePython $privatePy) {
            $py = $privatePy
            Step 90 'Using private environment / 使用已有私有环境'
        } else {
            Step 3 'Checking installed environments / 正在检查已有环境'
            $compatible = Find-CompatiblePython
            if ($compatible) {
                $message = "Compatible environment found:`n$compatible`n`nYes: use it directly.`nNo: install a private environment beside the EXE."
                $choice = [Windows.Forms.MessageBox]::Show($message,'SeaTCFNet Studio',[Windows.Forms.MessageBoxButtons]::YesNo,[Windows.Forms.MessageBoxIcon]::Question)
                if ($choice -eq [Windows.Forms.DialogResult]::Yes) { $py = $compatible } else { Install-Runtime; $py = $privatePy }
            } else {
                Install-Runtime; $py = $privatePy
            }
        }
        Start-Studio
    } catch {
        [Windows.Forms.MessageBox]::Show($_.Exception.Message,'SeaTCFNet Studio') | Out-Null
    }
    $form.Close()
})
$form.Add_Shown({$timer.Start()})
[void]$form.ShowDialog()
