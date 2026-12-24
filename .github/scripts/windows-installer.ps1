param(
    [Parameter(Mandatory)][ValidateSet('x64', 'arm64')][string]$Arch,
    [Parameter(Mandatory)][string]$OutputName
)
$ErrorActionPreference = 'Stop'
$setup = Join-Path $env:RUNNER_TEMP 'nsis-3.13-setup.exe'
$tools = Join-Path $env:RUNNER_TEMP 'nsis'
$url = 'https://downloads.sourceforge.net/project/nsis/NSIS%203/3.13/nsis-3.13-setup.exe'
Invoke-WebRequest $url -OutFile $setup -UserAgent 'Wget' -TimeoutSec 60 -MaximumRetryCount 3 -RetryIntervalSec 5
if ((Get-FileHash $setup -Algorithm SHA256).Hash -ne 'DB9A1038BBC0E53FEF24F423FD609979BD578E942F1BE1198DB186D1C42652A3') {
    throw 'NSIS installer digest mismatch'
}
$install = Start-Process $setup -ArgumentList "/S /D=$tools" -Wait -PassThru
if ($install.ExitCode -ne 0) { throw 'NSIS installation failed' }

$version = (Select-String -Path src/rust_core/Cargo.toml -Pattern '^version = "([^"]+)"$').Matches[0].Groups[1].Value
if ($version -notmatch '^(\d+\.\d+\.\d+)(?:[-+].*)?$') { throw 'Invalid version' }
$numeric = $Matches[1] + '.0'
& "$tools\makensis.exe" /WX /NOCD "/DARCH=$Arch" "/DVERSION=$version" "/DNUMERIC_VERSION=$numeric" .github/scripts/windows-installer.nsi
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Rename-Item -LiteralPath bm3dornl-installer.exe -NewName $OutputName
$installer = Join-Path $PWD $OutputName
$dir = Join-Path $env:LOCALAPPDATA 'Programs\BM3DORNL'
$exe = Join-Path $dir 'bm3dornl.exe'
$uninstaller = Join-Path $dir 'Uninstall.exe'
$shortcut = Join-Path ([Environment]::GetFolderPath('Programs')) 'BM3DORNL.lnk'
$notices = Join-Path $dir 'THIRD-PARTY-NOTICES.txt'
$nsisLicense = Join-Path $dir 'NSIS-LICENSE.txt'
$key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\BM3DORNL'

function Test-SetupExit([string]$Path, [bool]$Success) {
    $arguments = if ($Path -eq $uninstaller -and !$Success) { "/S _?=$dir" } else { '/S' }
    $p = Start-Process $Path -ArgumentList $arguments -Wait -PassThru
    if (($p.ExitCode -eq 0) -ne $Success) { throw "Unexpected exit code $($p.ExitCode) from $Path" }
}
function Assert-Absent([string[]]$Paths) {
    foreach ($path in $Paths) {
        if (Test-Path -LiteralPath $path) { throw "Unexpected file or registry entry at $path" }
    }
}

Assert-Absent @($dir, $shortcut, $key)
New-Item -ItemType Directory -Path $dir | Out-Null
$keep = Join-Path $dir 'user.txt'
Set-Content $keep 'keep'
Test-SetupExit $installer $false
Assert-Absent @($shortcut, $key, $exe, $uninstaller)
if ((Get-Content $keep) -ne 'keep') { throw 'Unrelated file modified' }
Remove-Item -LiteralPath $keep
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($shortcut)
$link.TargetPath = "$env:SystemRoot\System32\whoami.exe"
$link.Save()
Test-SetupExit $installer $false
Assert-Absent @($key, $exe, $uninstaller)
if ($shell.CreateShortcut($shortcut).TargetPath -ne $link.TargetPath) { throw 'Foreign shortcut modified' }
Remove-Item -LiteralPath $shortcut
Test-SetupExit $installer $true
if (!(Test-Path $shortcut) -or $shell.CreateShortcut($shortcut).TargetPath -ne $exe) { throw 'Wrong shortcut' }
if ((Get-ItemProperty $key).UninstallString -ne ('"' + $uninstaller + '"')) { throw 'Invalid uninstall command' }
Remove-Item -LiteralPath $uninstaller
Test-SetupExit $installer $true
if (!(Test-Path $uninstaller)) { throw 'Uninstaller repair failed' }
Remove-Item -LiteralPath $exe, $uninstaller, "$dir\LICENSE.txt", $notices, $nsisLicense
Remove-Item -LiteralPath $dir
Test-SetupExit $installer $true
if (!(Test-Path $exe) -or !(Test-Path $uninstaller)) { throw 'Missing folder repair failed' }
Set-Content $keep 'keep'
$license = Join-Path $dir 'LICENSE.txt'
Set-Content $license 'upgrade marker'
$handle = [IO.File]::Open($exe, 'Open', 'Read', 'None')
try {
    Test-SetupExit $installer $false
    Test-SetupExit $uninstaller $false
    if (!(Test-Path $shortcut) -or !(Test-Path $key)) { throw 'Locked uninstall changed registration' }
    if ((Get-Content $license) -ne 'upgrade marker') { throw 'Locked upgrade changed files' }
} finally { $handle.Dispose() }
Set-ItemProperty $key DisplayVersion 'old'
$handle = [IO.File]::Open($uninstaller, 'Open', 'Read', 'Read')
try {
    Test-SetupExit $installer $false
    if ((Get-ItemProperty $key).DisplayVersion -ne 'old') { throw 'Failed upgrade changed the version' }
} finally { $handle.Dispose() }
$old = "$env:SystemRoot\System32\where.exe"
Copy-Item -LiteralPath $old -Destination $exe
$handle = [IO.File]::Open($notices, 'Open', 'Read', 'None')
try {
    Test-SetupExit $installer $false
    if ((Get-FileHash $exe).Hash -ne (Get-FileHash $old).Hash) { throw 'Failed upgrade replaced the program' }
    if ((Get-ItemProperty $key).DisplayVersion -ne 'old') { throw 'Failed text write changed the version' }
} finally { $handle.Dispose() }
Set-Content $license 'upgrade marker'
# The installed layout of 0.15.0 has neither file.
Remove-Item -LiteralPath $notices, $nsisLicense
Test-SetupExit $installer $true
if ((Get-FileHash $exe).Hash -ne (Get-FileHash bm3dornl-gui.exe).Hash) { throw 'Wrong program' }
if ((Get-FileHash $license).Hash -ne (Get-FileHash LICENSE).Hash) { throw 'Upgrade failed' }
if ((Get-FileHash $notices).Hash -ne (Get-FileHash src/rust_core/crates/bm3d_gui_egui/THIRD-PARTY-NOTICES.txt).Hash) { throw 'Wrong notices' }
if (!(Select-String -Path $nsisLicense -Pattern 'zlib/libpng license' -Quiet)) { throw 'Wrong NSIS license' }
if ((Get-ItemProperty $key).DisplayVersion -ne $version) { throw 'Wrong version' }
$link = $shell.CreateShortcut($shortcut)
$link.TargetPath = "$env:SystemRoot\System32\whoami.exe"
$link.Save()
$handle = [IO.File]::Open($license, 'Open', 'Read', 'None')
try {
    Test-SetupExit $uninstaller $false
    if (!(Test-Path $key) -or !(Test-Path $uninstaller)) { throw 'Cannot retry removal' }
} finally { $handle.Dispose() }
$handle = [IO.File]::Open($uninstaller, 'Open', 'Read', 'Read')
try {
    Test-SetupExit $uninstaller $false
    if (!(Test-Path $key) -or !(Test-Path $uninstaller)) { throw 'Cannot retry removal of the uninstaller' }
} finally { $handle.Dispose() }
Test-SetupExit $uninstaller $true
Assert-Absent @($exe, $uninstaller, $key, $license, $notices, $nsisLicense)
if (!(Test-Path $shortcut) -or (Get-Content $keep) -ne 'keep') { throw 'User data removed' }
Remove-Item -LiteralPath $shortcut, $keep
Test-SetupExit $installer $true
Test-SetupExit $uninstaller $true
Assert-Absent @($dir, $shortcut, $key)
