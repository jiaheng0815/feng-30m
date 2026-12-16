# 构建 CUDA 版 PC 引擎（MSVC cl/link + nvcc）。只在装好 VS Build Tools 与 CUDA Toolkit
# 的机器上使用；不带 CUDA 的 MinGW/g++ 构建见 build_pc_chat.ps1。
#
# 产出（不覆盖 MinGW 版产物）：
#   pc\pc_chat_cuda.exe      聊天运行时（q2 KV，GEMV 走 GPU）
#   pc\pc_bench_cuda.exe     速度基准（q2 KV）
#   pc\pc_kv_suite_cuda.exe  32 题矩阵套件（q2 KV）
#   pc\pc_mt_suite_cuda.exe  多轮回归套件（q2 KV）
#   pc\pc_check_cuda.exe     fp32 KV 一致性自检（与 CPU 版 pc_check 同口径）
#
# 用法： .\build_pc_cuda.ps1 [-CudaPath <CUDA 根目录>] [-Arch sm_120]
param(
    [string]$CudaPath = $env:CUDA_PATH,
    [string]$Arch = "sm_120"
)
$ErrorActionPreference = "Stop"

# cl/link 需要 VS 开发者环境（INCLUDE/LIB/PATH）。若尚未加载，用 vcvars64.bat 自动导入。
function Import-VcVars {
    if ($env:VSCMD_VER) { return }        # 已在 VS 开发者终端里
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { throw "找不到 vswhere（需要 Visual Studio Build Tools）" }
    $vsPath = & $vswhere -latest -products * -property installationPath | Select-Object -First 1
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) { throw "找不到 vcvars64.bat：$vcvars" }
    $lines = & cmd /c "`"$vcvars`" >nul 2>&1 && set"
    foreach ($line in $lines) {
        $i = $line.IndexOf('=')
        if ($i -gt 0) { Set-Item -Path ("env:" + $line.Substring(0, $i)) -Value $line.Substring($i + 1) }
    }
    Write-Host "已加载 VS 开发者环境：$vsPath" -ForegroundColor DarkGray
}
function Quote-Arg([string]$a) {
    if ($a.Length -gt 0 -and $a -notmatch '[\s"]') { return $a }
    $s = [regex]::Replace($a, '(\\*)"', '$1$1\"')
    $s = [regex]::Replace($s, '(\\+)$', '$1$1')
    return '"' + $s + '"'
}

function Invoke-Native([string]$exe, [string[]]$argv) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exe
    $psi.Arguments = (($argv | ForEach-Object { Quote-Arg $_ }) -join ' ')
    $psi.WorkingDirectory = (Get-Location).Path
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $stdout = $p.StandardOutput.ReadToEnd()
    $stderr = $p.StandardError.ReadToEnd()
    $p.WaitForExit()
    if ($stdout) { Write-Host $stdout }
    if ($stderr) { Write-Host $stderr }
    return $p.ExitCode
}

Import-VcVars

if (-not $CudaPath -or -not (Test-Path (Join-Path $CudaPath "bin\nvcc.exe"))) {
    $root = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $root) {
        $CudaPath = (Get-ChildItem $root -Directory | Sort-Object Name -Descending |
                     Select-Object -First 1).FullName
    }
}
$nvcc = Join-Path $CudaPath "bin\nvcc.exe"
if (-not (Test-Path $nvcc)) { throw "找不到 nvcc：$nvcc（用 -CudaPath 指定 CUDA 安装目录）" }
foreach ($tool in @("cl", "link")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "找不到 $tool（请在 VS 开发者环境 / 已配置 PATH 的终端里运行）"
    }
}

Push-Location $PSScriptRoot
try {
    $objRoot = Join-Path $PSScriptRoot "cuda_obj"
    $objQ2 = Join-Path $objRoot "q2"
    $objFp32 = Join-Path $objRoot "fp32"
    New-Item -ItemType Directory -Force -Path $objQ2, $objFp32 | Out-Null

    # v4.0 起核心是 C23、驱动是 C++23，两个 /std: 选项互斥（同给会报
    # error D8016），所以核心与驱动分开编译；nvcc 没有 C 模式，feng_cuda.cu 永久留 C++。
    # /I. 是 B-02 修复：core/feng_llm.c、feng_quant.c 在 FENG_USE_CUDA 下 include
    # "feng_cuda.h"，而该头文件只存在于 pc/——cl 对引号 include 的搜索路径是
    # 「包含者所在目录 → /I → INCLUDE」，不含 cwd 之外的 pc/，没有 /I. 时 [1/4]
    # 就 C1083。脚本已 Push-Location $PSScriptRoot，Invoke-Native 的
    # WorkingDirectory 也是 pc/，"/I." 稳定命中。
    $cFlags = @(
        "/nologo", "/c", "/O2", "/std:clatest", "/TC", "/utf-8", "/wd4996",
        "/DFENG_USE_CUDA=1", "/DFENG_FP16_WEIGHTS=1", "/DFENG_MAX_SCORES=32768",
        "/DFENG_USE_OMP=1", "/openmp", "/I..\core", "/I."
    )
    $cxxFlags = @(
        "/nologo", "/c", "/O2", "/std:c++latest", "/TP", "/utf-8",
        "/EHs-c-", "/GR-", "/D_HAS_EXCEPTIONS=0", "/wd4996",
        "/DFENG_USE_CUDA=1", "/DFENG_FP16_WEIGHTS=1", "/DFENG_MAX_SCORES=32768",
        "/DFENG_USE_OMP=1", "/openmp", "/I..\core", "/I."
    )
    $kvQ2 = @("/DFENG_KV_Q2=1", "/DFENG_KV_Q2_BLOCK=8")
    $core = @(
        "..\core\feng_model.c", "..\core\feng_llm.c", "..\core\feng_quant.c",
        "..\core\feng_smp.c", "..\core\feng_tokenizer.c", "..\core\feng_sample.c",
        "..\core\feng_calc.c", "..\core\feng_tools.c", "..\core\feng_memory.c"
    )
    $driversQ2 = @(
        "pc_chat.cpp", "pc_bench.cpp", "pc_kv_suite.cpp", "pc_mt_suite.cpp"
    )
    $continue = $ErrorActionPreference
    $ErrorActionPreference = "Continue"     # 原生命令的 stderr 不能中断脚本

    Write-Host "[1/4] cl 编译核心（C23）q2 / fp32 两套 ..." -ForegroundColor Cyan
    if ((Invoke-Native "cl" ($cFlags + $kvQ2 + $core + "/Fo$objQ2\")) -ne 0) {
        throw "cl 编译失败（核心 q2）"
    }
    if ((Invoke-Native "cl" ($cFlags + $core + "/Fo$objFp32\")) -ne 0) {
        throw "cl 编译失败（核心 fp32）"
    }

    Write-Host "[2/4] cl 编译驱动（C++23）..." -ForegroundColor Cyan
    if ((Invoke-Native "cl" ($cxxFlags + $kvQ2 + $driversQ2 + "/Fo$objQ2\")) -ne 0) {
        throw "cl 编译失败（驱动 q2）"
    }
    if ((Invoke-Native "cl" ($cxxFlags + @("pc_check.cpp") + "/Fo$objFp32\")) -ne 0) {
        throw "cl 编译失败（pc_check）"
    }

    Write-Host "[3/4] nvcc 编译 feng_cuda.cu（-fmad=false 保证与 CPU 同序）..." -ForegroundColor Cyan
    $cudaObj = Join-Path $objRoot "feng_cuda.obj"
    $nvccArgs = @("-arch=$Arch", "-O3", "-std=c++20", "-fmad=false",
        "-Xcompiler", "/utf-8 /O2 /EHs-c-", "-DFENG_USE_CUDA=1",
        "-DFENG_FP16_WEIGHTS=1", "-DFENG_MAX_SCORES=32768",
        "-DFENG_KV_Q2=1", "-DFENG_KV_Q2_BLOCK=8", "-I..\core",
        "-c", "feng_cuda.cu", "-o", $cudaObj)
    if ((Invoke-Native $nvcc $nvccArgs) -ne 0) { throw "nvcc 编译失败" }

    Write-Host "[4/4] 链接 CUDA 版运行时 ..." -ForegroundColor Cyan
    $cudaLibDir = Join-Path $CudaPath "lib\x64"
    $cudart = Join-Path $cudaLibDir "cudart.lib"
    $linkCommon = @("/nologo", $cudart, ("/LIBPATH:" + $cudaLibDir))
    function Get-Objs([string]$dir, [string[]]$sources) {
        $sources | ForEach-Object {
            Join-Path $dir ([IO.Path]::GetFileNameWithoutExtension($_) + ".obj")
        }
    }
    foreach ($d in $driversQ2) {
        $name = [IO.Path]::GetFileNameWithoutExtension($d)
        $out = Join-Path $PSScriptRoot ("{0}_cuda.exe" -f $name)
        $linkArgs = $linkCommon + @("/OUT:$out", (Join-Path $objQ2 ("{0}.obj" -f $name))) `
            + @(Get-Objs $objQ2 $core) + @($cudaObj)
        if ((Invoke-Native "link" $linkArgs) -ne 0) { throw "链接失败：$name" }
        Write-Host ("  已生成 " + (Split-Path $out -Leaf)) -ForegroundColor Green
    }
    $out = Join-Path $PSScriptRoot "pc_check_cuda.exe"
    $linkArgs = $linkCommon + @("/OUT:$out", (Join-Path $objFp32 "pc_check.obj")) `
        + @(Get-Objs $objFp32 $core) + @($cudaObj)
    if ((Invoke-Native "link" $linkArgs) -ne 0) { throw "链接失败：pc_check" }
    Write-Host "  已生成 pc_check_cuda.exe" -ForegroundColor Green

    $ErrorActionPreference = $continue
} finally {
    Pop-Location
}
