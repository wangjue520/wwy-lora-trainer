param([Parameter(ValueFromRemainingArguments=$true)][string[]]$TrainerArgs)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $root 'data'
try {
    [IO.Directory]::CreateDirectory($logDir) | Out-Null
    $log = Join-Path $logDir 'startup-bootstrap.log'
    "[启动] $([DateTime]::Now.ToString('s'))" | Set-Content -LiteralPath $log -Encoding UTF8
    $py = Join-Path $root 'python\python.exe'
    $runner = Join-Path $PSScriptRoot 'standalone.py'
    if (!(Test-Path -LiteralPath $runner -PathType Leaf)) {
        throw '缺少 scripts\standalone.py。请完整解压发行包，保留 app、web、scripts 等原目录结构。'
    }
    if (!(Test-Path -LiteralPath $py -PathType Leaf)) {
        $bootstrap = Join-Path $PSScriptRoot 'bootstrap_python.ps1'
        if (!(Test-Path -LiteralPath $bootstrap -PathType Leaf)) { throw '便携 Python 和自动下载脚本都不存在，请重新解压。' }
        Write-Host '[准备] 缺少便携 Python，下载并校验。失败详情见 data\startup-bootstrap.log。'
        $scratch = Join-Path $logDir 'runtime_tmp'
        [IO.Directory]::CreateDirectory($scratch) | Out-Null
        $env:TEMP = $env:TMP = $env:TMPDIR = $scratch
        & $bootstrap -LauncherDir $root -ArchivePath (Join-Path $scratch 'portable-python.tar.gz') *>> $log
        if (!(Test-Path -LiteralPath $py -PathType Leaf)) { throw '便携 Python 下载或校验失败。请检查日志中的下载地址、网络、剩余磁盘或解压错误。' }
    }
    & $py -I -X utf8 -u $runner @TrainerArgs
    if ($LASTEXITCODE) { throw "训练器退出码 $LASTEXITCODE。请查看 data\deployment.log；若没有该文件，检查便携 Python 和 Windows VC++ 运行库。" }
    exit 0
} catch {
    Write-Host "[失败] $($_.Exception.Message)" -ForegroundColor Red
    if ($log) {
        try { $_ | Out-String | Add-Content -LiteralPath $log -Encoding UTF8 } catch {}
        Write-Host "引导日志：$log"
    }
    Write-Host '发送给 AI 前请检查日志中的个人路径和凭据。'
    exit 1
}
