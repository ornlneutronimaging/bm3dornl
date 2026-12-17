Unicode true
SetCompressor zlib
RequestExecutionLevel user
AllowSkipFiles off

!include "MUI2.nsh"
!include "x64.nsh"

!define APP "BM3DORNL"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\BM3DORNL"
!define MUI_ICON "resources\bm3dornl.ico"
!define MUI_UNICON "resources\bm3dornl.ico"

Name "${APP} (${ARCH})"
OutFile "bm3dornl-installer.exe"
InstallDir "$LOCALAPPDATA\Programs\BM3DORNL"
VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "${APP}"
VIAddVersionKey "FileDescription" "${APP} installer (${ARCH})"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "Copyright (c) 2024-2026, UT-Battelle, LLC (Oak Ridge National Laboratory)"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Function .onInit
!if "${ARCH}" == "arm64"
    ${Unless} ${IsNativeARM64}
!else if "${ARCH}" == "x64"
    ${Unless} ${IsNativeAMD64}
!else
    !error "Unsupported architecture"
!endif
        MessageBox MB_ICONSTOP|MB_OK "This installer requires ${ARCH} Windows. Download the installer for your system type." /SD IDOK
        Abort
    ${EndUnless}
FunctionEnd

Section
    SetShellVarContext current
    ClearErrors
    SetOutPath "$INSTDIR"
    IfErrors 0 +2
    Abort "Cannot create the installation folder at $INSTDIR."
    File /oname=bm3dornl.exe "bm3dornl-gui.exe"
    File /oname=LICENSE.txt "LICENSE"
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    IfErrors 0 +2
    Abort "Could not write the uninstaller to $INSTDIR."
    CreateShortcut "$SMPROGRAMS\${APP}.lnk" "$INSTDIR\bm3dornl.exe"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${APP}"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\bm3dornl.exe"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
    IfErrors 0 +2
    Abort "Setup could not complete. Close BM3DORNL and run setup again."
SectionEnd

Section "Uninstall"
    SetShellVarContext current
    ClearErrors
    Delete "$INSTDIR\bm3dornl.exe"
    IfErrors 0 +2
    Abort "Close BM3DORNL and try uninstalling again."
    Delete "$INSTDIR\LICENSE.txt"
    Delete "$SMPROGRAMS\${APP}.lnk"
    DeleteRegKey HKCU "${UNINSTALL_KEY}"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
SectionEnd
