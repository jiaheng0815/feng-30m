<#
  一键烧录 feng-30m 到 ESP32-S3 (N32R16V)
  用法:  .\flash.ps1 -Port COM20 [-SkipBuild] [-Monitor]
         [-ModelDir .\model_export_4.0-embed] [-KvMode q2|int8]
         [-EspIdfPath <esp-idf 目录>] [-EspToolPy <python.exe>]
         .\flash.ps1 -VerifyOnly [-ModelDir .\model_export_4.0-embed]   # 只校验，不烧录

  工具链不再写死盘符：优先用参数，其次用环境变量 IDF_PATH / IDF_TOOLS_PATH /
  ESPTOOL_PY；都没有时给出提示（若当前终端已经跑过 export.ps1 可忽略）。
#>
param(
    [string]$Port,
    [switch]$SkipBuild,
    [switch]$Monitor,
    [switch]$VerifyOnly,
    [string]$ModelDir = "",
    [ValidateSet("q2", "int8")]
    [string]$KvMode = "q2",
    [string]$EspIdfPath = $env:IDF_PATH,
    [string]$EspToolPy = $env:ESPTOOL_PY
)

# 分区偏移/大小必须与 partitions.csv 一致（model / tokdata）。
$ModelOffset = 0x110000
$ModelSize   = 0xEF0000
$TokOffset   = 0x1000000
$TokSize     = 0x80000

$ErrorActionPreference = "Stop"

function Invoke-Checked {
    param([string]$Exe, [string[]]$Argv, [string]$What)
    & $Exe @Argv
    if ($LASTEXITCODE -ne 0) {
        throw "$What 失败（exit $LASTEXITCODE）：$Exe $($Argv -join ' ')"
    }
}

if ([string]::IsNullOrWhiteSpace($ModelDir)) {
    $ModelDir = Join-Path $PSScriptRoot "model_export_4.0-embed"
    if (-not (Test-Path -LiteralPath (Join-Path $ModelDir "model.bin") -PathType Leaf)) {
        throw "找不到当前发布模型 $ModelDir/model.bin；请用 -ModelDir 显式指定其他导出"
    }
}

# 先校验文件与大小，再动 flash：避免刷完固件才发现模型缺失/超分区。
$model = Join-Path $ModelDir "model.bin"
$tok   = Join-Path $ModelDir "tokenizer.bin"
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) {
    throw "model.bin not found in $ModelDir（先跑 board\tools\export_model.py）"
}
if (-not (Test-Path -LiteralPath $tok -PathType Leaf)) {
    throw "tokenizer.bin not found in $ModelDir（先跑 board\tools\export_model.py）"
}
$modelItem = Get-Item -LiteralPath $model
$tokItem   = Get-Item -LiteralPath $tok
$modelLen = $modelItem.Length
$tokLen   = $tokItem.Length
if ($modelLen -eq 0) {
    throw "model.bin 为空，拒绝烧录：$model"
}
if ($tokLen -eq 0) {
    throw "tokenizer.bin 为空，拒绝烧录：$tok"
}
if ($modelLen -gt $ModelSize) {
    throw "model.bin $modelLen B 超过分区 0xEF0000（$ModelSize B），会覆盖 tokdata"
}
if ($tokLen -gt $TokSize) {
    throw "tokenizer.bin $tokLen B 超过 tokdata 分区 0x80000（$TokSize B）"
}
Write-Host ("model.bin {0:N0} B（余 {1:N0} B）；tokenizer.bin {2:N0} B（余 {3:N0} B）" -f `
    $modelLen, ($ModelSize - $modelLen), $tokLen, ($TokSize - $tokLen)) -ForegroundColor DarkGray

# 所有导出都打印实际 SHA256；发布目录额外过 weights/manifest.json 的严格门禁。
$modelHash = (Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash
$tokHash   = (Get-FileHash -LiteralPath $tok -Algorithm SHA256).Hash
Write-Host "SHA256 model.bin     $modelHash" -ForegroundColor DarkGray
Write-Host "SHA256 tokenizer.bin $tokHash" -ForegroundColor DarkGray

$repoRoot = Split-Path -Path $PSScriptRoot -Parent
$verifyScript = Join-Path $repoRoot "tools\verify_weights.py"
$py = if ([string]::IsNullOrWhiteSpace($EspToolPy)) { "python" } else { $EspToolPy }
$selectedDir = (Resolve-Path -LiteralPath $ModelDir).Path
$manifestDir = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "model_export_4.0-embed"))
if ($selectedDir -eq $manifestDir) {
    Write-Host "== 校验 weights/manifest.json（strict）==" -ForegroundColor Cyan
    Invoke-Checked $py @($verifyScript, "--strict") "权重 manifest 严格校验"
}
else {
    # 旧接口允许 -ModelDir 指向其他导出，而全局 manifest 只收录发布目录。
    # 为保持兼容，其他导出必须通过 export_model.py 生成的双 SHA256 自校验。
    $exportInfoPath = Join-Path $ModelDir "export_info.json"
    if (-not (Test-Path -LiteralPath $exportInfoPath -PathType Leaf)) {
        throw "非发布导出缺少 export_info.json，无法校验 SHA256：$ModelDir"
    }
    $exportInfo = Get-Content -LiteralPath $exportInfoPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $expectedModelHash = [string]$exportInfo.model_sha256
    $expectedTokHash   = [string]$exportInfo.tokenizer_sha256
    if ($expectedModelHash -notmatch "^[0-9a-fA-F]{64}$" -or
        $expectedTokHash -notmatch "^[0-9a-fA-F]{64}$") {
        throw "export_info.json 缺少有效的 model_sha256 / tokenizer_sha256：$exportInfoPath"
    }
    if ($modelHash -ne $expectedModelHash) {
        throw "model.bin SHA256 与 export_info.json 不一致，拒绝烧录"
    }
    if ($tokHash -ne $expectedTokHash) {
        throw "tokenizer.bin SHA256 与 export_info.json 不一致，拒绝烧录"
    }
    Write-Host "自定义导出 SHA256 与 export_info.json 一致" -ForegroundColor DarkGray
}

if ($VerifyOnly) {
    Write-Host "== verify-only 完成，未构建或烧录 ==" -ForegroundColor Green
    return
}

if ([string]::IsNullOrWhiteSpace($Port)) {
    throw "烧录必须指定 -Port"
}

if (Test-Path $EspIdfPath) {
    & (Join-Path $EspIdfPath "export.ps1") | Out-Null
}
else {
    Write-Warning "未找到 esp-idf（-EspIdfPath 或环境变量 IDF_PATH）；若当前 shell 已执行过 export.ps1 可忽略。"
}

$kvArg = if ($KvMode -eq "q2") { "-DFENG_USE_Q2_KV=ON" } else { "-DFENG_USE_Q2_KV=OFF" }

Push-Location $PSScriptRoot
try {
    if (-not $SkipBuild) {
        Write-Host "== build（KV=$KvMode）==" -ForegroundColor Cyan
        Invoke-Checked "idf.py" @($kvArg, "build") "idf.py build"
    }
    Write-Host "== flash firmware + partition table ==" -ForegroundColor Cyan
    Invoke-Checked "idf.py" @("--port", $Port, "flash") "idf.py flash"

    Write-Host "== flash model partitions ==" -ForegroundColor Cyan
    Invoke-Checked $py @("-m", "esptool", "--chip", "esp32s3", "--port", $Port,
        "--baud", "921600", "write_flash", "$ModelOffset", "$model", "$TokOffset", "$tok") `
        "esptool write_flash"

    Write-Host "== done ==" -ForegroundColor Green
    if ($Monitor) {
        Invoke-Checked "idf.py" @("--port", $Port, "monitor") "idf.py monitor"
    }
}
finally {
    Pop-Location
}
