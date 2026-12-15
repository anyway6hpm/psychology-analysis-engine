param(
    [string[]]$ExtraShortcutDirs = @()
)

$ws = New-Object -ComObject WScript.Shell
$workDir = Join-Path $PSScriptRoot "dist\PsychologyAnalysisEngine"
$exePath = Join-Path $workDir "PsychologyAnalysisEngine.exe"

if (-not (Test-Path $exePath)) {
    Write-Error "未找到可执行文件: $exePath，请先运行 build_desktop.py。"
    exit 1
}

$targets = @([Environment]::GetFolderPath('Desktop'))
foreach ($extra in $ExtraShortcutDirs) {
    if ($extra -and (Test-Path $extra) -and ($targets -notcontains $extra)) {
        $targets += $extra
    }
}

foreach ($dt in $targets) {
    $lnkPath = Join-Path $dt "心理学分析引擎.lnk"
    $s = $ws.CreateShortcut($lnkPath)
    $s.TargetPath = $exePath
    $s.WorkingDirectory = $workDir
    $s.WindowStyle = 1
    $s.Description = "Psychology Analysis Engine V2.0 桌面端"
    $s.Save()
    Write-Host "成功生成快捷方式: $lnkPath -> $exePath"
}
