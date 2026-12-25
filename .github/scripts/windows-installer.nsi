Unicode true
SetCompressor zlib
RequestExecutionLevel user
AllowSkipFiles off

!include "MUI2.nsh"
!include "x64.nsh"
!include "Win\COM.nsh"

!define APP "BM3DORNL"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\BM3DORNL"
!define MUI_ICON "resources\bm3dornl.ico"
!define MUI_UNICON "resources\bm3dornl.ico"

Name "${APP} (${ARCH})"
OutFile "bm3dornl-installer.exe"
InstallDir "$LOCALAPPDATA\Programs\BM3DORNL"
VIProductVersion "${NUMERIC_VERSION}"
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

!macro CheckShortcut
    StrCpy $4 ""
    StrCpy $0 0
    !insertmacro ComHlpr_CreateInProcInstance ${CLSID_ShellLink} ${IID_IShellLink} r0 ""
    ${If} $0 != 0
        StrCpy $1 0
        ${IUnknown::QueryInterface} $0 '("${IID_IPersistFile}",.r1)'
        ${If} $1 != 0
            ${IPersistFile::Load} $1 '("$SMPROGRAMS\${APP}.lnk",0).r2'
            ${If} $2 == 0
                ${IShellLink::GetPath} $0 '(.r4,${NSIS_MAX_STRLEN},0,4).r2'
            ${EndIf}
            ${IUnknown::Release} $1 ""
        ${EndIf}
        ${IUnknown::Release} $0 ""
    ${EndIf}
!macroend

!macro StopWith message
    MessageBox MB_ICONSTOP|MB_OK "${message}" /SD IDOK
    SetErrorLevel 1
    Abort
!macroend

!macro WriteText name source
    File "/oname=${name}" "${source}"
    ${If} ${Errors}
        !insertmacro StopWith "Could not write ${name}. Close the file and retry."
    ${EndIf}
!macroend

!macro RemoveText name
    ${If} ${FileExists} "$INSTDIR\${name}"
        Delete "$INSTDIR\${name}"
        ${If} ${Errors}
            !insertmacro StopWith "Could not remove ${name}. Close the file and retry."
        ${EndIf}
    ${EndIf}
!macroend

!macro CheckProgram
    ${If} ${FileExists} "$INSTDIR\bm3dornl.exe"
        System::Call 'kernel32::CreateFileW(w "$INSTDIR\bm3dornl.exe", i 0x40010000, i 0, p 0, i 3, i 0, p 0) p.r0'
        ${If} $0 = -1
            !insertmacro StopWith "Close BM3DORNL and check that the program file is writable before retrying."
        ${EndIf}
        System::Call 'kernel32::CloseHandle(p r0)'
    ${EndIf}
!macroend

Section
    SetShellVarContext current
    ReadRegStr $5 HKCU "${UNINSTALL_KEY}" "UninstallString"
    ${If} $5 != '"$INSTDIR\Uninstall.exe"'
        ${If} $5 != ""
            !insertmacro StopWith "Remove the existing BM3DORNL installation before continuing."
        ${EndIf}
        ${If} ${FileExists} "$INSTDIR\*.*"
            System::Call 'shlwapi::PathIsDirectoryEmptyW(w "$INSTDIR") i.r0'
            ${If} $0 == 0
                !insertmacro StopWith "The installation folder contains other files. Move them before installing BM3DORNL."
            ${EndIf}
        ${EndIf}
    ${EndIf}
    ${If} ${FileExists} "$SMPROGRAMS\${APP}.lnk"
        !insertmacro CheckShortcut
        ${If} $4 != "$INSTDIR\bm3dornl.exe"
            !insertmacro StopWith "Another Start menu shortcut uses the name BM3DORNL."
        ${EndIf}
    ${EndIf}
    !insertmacro CheckProgram
    ClearErrors
    SetOutPath "$INSTDIR"
    ${If} ${Errors}
        !insertmacro StopWith "Cannot create the installation folder at $INSTDIR."
    ${EndIf}
    WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${APP}"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\bm3dornl.exe"
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
    ${If} ${Errors}
        !insertmacro StopWith "Could not write the uninstall registry entry."
    ${EndIf}
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    ${If} ${Errors}
        !insertmacro StopWith "Could not write the uninstaller to $INSTDIR."
    ${EndIf}
    SetOverwrite try
    !insertmacro WriteText "LICENSE.txt" "LICENSE"
    !insertmacro WriteText "THIRD-PARTY-NOTICES.txt" "src\rust_core\crates\bm3d_gui_egui\THIRD-PARTY-NOTICES.txt"
    !insertmacro WriteText "NSIS-LICENSE.txt" "${NSISDIR}\COPYING"
    SetOverwrite on
    File /oname=bm3dornl.exe "bm3dornl-gui.exe"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
    ${If} ${Errors}
        !insertmacro StopWith "Could not record the installed version."
    ${EndIf}
    CreateShortcut "$SMPROGRAMS\${APP}.lnk" "$INSTDIR\bm3dornl.exe"
    ${If} ${Errors}
        !insertmacro StopWith "Could not create the BM3DORNL Start menu shortcut."
    ${EndIf}
SectionEnd

Section "Uninstall"
    SetShellVarContext current
    ReadRegStr $5 HKCU "${UNINSTALL_KEY}" "UninstallString"
    ${If} $5 != '"$INSTDIR\Uninstall.exe"'
        !insertmacro StopWith "Cannot verify this installation. Run the registered uninstaller."
    ${EndIf}
    !insertmacro CheckProgram
    ClearErrors
    ${If} ${FileExists} "$INSTDIR\bm3dornl.exe"
        Delete "$INSTDIR\bm3dornl.exe"
        ${If} ${Errors}
            !insertmacro StopWith "Could not remove bm3dornl.exe. Close BM3DORNL and retry."
        ${EndIf}
    ${EndIf}
    !insertmacro RemoveText "LICENSE.txt"
    !insertmacro RemoveText "THIRD-PARTY-NOTICES.txt"
    !insertmacro RemoveText "NSIS-LICENSE.txt"
    ${If} ${FileExists} "$SMPROGRAMS\${APP}.lnk"
        !insertmacro CheckShortcut
        ${If} $4 == "$INSTDIR\bm3dornl.exe"
            ClearErrors
            Delete "$SMPROGRAMS\${APP}.lnk"
            ${If} ${Errors}
                !insertmacro StopWith "Could not remove the BM3DORNL Start menu shortcut."
            ${EndIf}
        ${EndIf}
    ${EndIf}
    ClearErrors
    Delete "$INSTDIR\Uninstall.exe"
    ${If} ${Errors}
        !insertmacro StopWith "Could not remove the uninstaller at $INSTDIR\Uninstall.exe."
    ${EndIf}
    DeleteRegKey HKCU "${UNINSTALL_KEY}"
    ${If} ${Errors}
        !insertmacro StopWith "Could not remove the uninstall registry entry."
    ${EndIf}
    RMDir "$INSTDIR"
SectionEnd
