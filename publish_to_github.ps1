<#
.SYNOPSIS
    一键将 Psychology Analysis Engine 推送至 GitHub 公开仓库并上传 Windows 桌面版 Release 压缩包。
#>
param(
    [string]$RepoName = "psychology-analysis-engine",
    [string]$Tag = "v3.0.0",
    [string]$Visibility = "public"
)

$ErrorActionPreference = "Stop"
$env:Path = "C:\Program Files\Git\cmd;C:\Program Files\GitHub CLI;" + $env:Path

$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoDir

Write-Host "1. 检查 GitHub CLI 登录状态..." -ForegroundColor Cyan
gh auth status 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "尚未登录 GitHub，将打开浏览器完成安全授权登录..." -ForegroundColor Yellow
    gh auth login --hostname github.com --git-protocol https --web
}

$ReleaseZip = Join-Path $env:TEMP "PsychologyAnalysisEngine-$Tag-Windows-x64.zip"
$DistDir = Join-Path $RepoDir "dist\PsychologyAnalysisEngine"
if ((Test-Path $DistDir) -and (-not (Test-Path $ReleaseZip))) {
    Write-Host "2. 打包 Windows 独立桌面版 ZIP -> $ReleaseZip" -ForegroundColor Cyan
    Compress-Archive -Path "$DistDir\*" -DestinationPath $ReleaseZip -Force
}

Write-Host "3. 创建或推送到 GitHub 仓库 ($RepoName)..." -ForegroundColor Cyan
$hasOrigin = (git remote) -contains "origin"
if (-not $hasOrigin) {
    gh repo create $RepoName --$Visibility --source=. --remote=origin --push --description "Apple macOS-style psychological data analysis app with IBM SPSS 27 dual-engine native charting & APA 7th Word reports"
} else {
    git push -u origin main
}

Write-Host "4. 创建 GitHub Release ($Tag)..." -ForegroundColor Cyan
if (Test-Path $ReleaseZip) {
    gh release create $Tag $ReleaseZip --title "Psychology Analysis Engine $Tag (Apple UI + SPSS 27 Dual-Engine)" --notes "全新 Apple macOS 极简桌面界面（默认小白模式 + 专业模式）、问卷星文字智能转换、一键全自动体检、双引擎 SPSS 27 原生出图与 APA 7th 真三线表 Word 报告导出。"
} else {
    gh release create $Tag --title "Psychology Analysis Engine $Tag" --notes "Psychology Analysis Engine $Tag Release"
}

Write-Host "✅ 发布完成！" -ForegroundColor Green
