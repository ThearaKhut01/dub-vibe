; Inno Setup 6 installer script for DubVibe Studio (standalone Windows x64, no bundled AI models).
; Packages:
;   - dub-vibe.exe (Tauri v2 WebView2 desktop app + React frontend)
;   - binaries\dubvibe-backend-complete\ (PyInstaller Python 3.12 runtime + CPU PyTorch + Whisper/Demucs/VoxCPM libs + FFmpeg/FFprobe)
; AI models are NOT bundled — users download models on demand inside the in-app AI Models manager.

#ifndef AppExe
  #define AppExe "..\src-tauri\target-release\release\dub-vibe.exe"
#endif
#ifndef SidecarDir
  #define SidecarDir "..\src-tauri\target\sidecar-dist\dubvibe-backend-complete"
#endif

[Setup]
AppId={{8F6A2E4B-5C1D-4E93-A2B7-6D3C9F1A8E42}
AppName=DubVibe Studio
AppVersion=0.1.0
AppVerName=DubVibe Studio 0.1.0
AppPublisher=DubVibe Studio
AppPublisherURL=https://github.com/ThearaKhut01/dub-vibe
AppSupportURL=https://github.com/ThearaKhut01/dub-vibe/issues
AppUpdatesURL=https://github.com/ThearaKhut01/dub-vibe/releases
AppCopyright=Copyright (c) 2026 DubVibe Studio Contributors
VersionInfoVersion=0.1.0.0
VersionInfoCompany=DubVibe Studio
VersionInfoDescription=DubVibe Studio Installer
VersionInfoProductName=DubVibe Studio
VersionInfoProductVersion=0.1.0.0
VersionInfoCopyright=Copyright (c) 2026 DubVibe Studio Contributors
LicenseFile=..\LICENSE
DefaultDirName={autopf}\DubVibe Studio
DefaultGroupName=DubVibe Studio
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=..\src-tauri\icons\icon.ico
UninstallDisplayIcon={app}\dub-vibe.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
OutputDir=..\dist-installer
OutputBaseFilename=DubVibe Studio_0.1.0_x64-setup
CloseApplications=yes
DisableProgramGroupPage=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#AppExe}"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SidecarDir}\*"; DestDir: "{app}\binaries\dubvibe-backend-complete"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\DubVibe Studio"; Filename: "{app}\dub-vibe.exe"; IconFilename: "{app}\dub-vibe.exe"
Name: "{autodesktop}\DubVibe Studio"; Filename: "{app}\dub-vibe.exe"; IconFilename: "{app}\dub-vibe.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\dub-vibe.exe"; Description: "{cm:LaunchProgram,DubVibe Studio}"; Flags: nowait postinstall skipifsilent
