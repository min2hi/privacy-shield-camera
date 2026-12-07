#ifndef ReleaseVersion
  #error Pass /dReleaseVersion=2.0.1 (or the intended numeric version)
#endif
#ifndef BundleDir
  #error Pass /dBundleDir pointing to the complete PyInstaller output directory
#endif
#ifndef InstallerDir
  #error Pass /dInstallerDir pointing to the desired installer output directory
#endif

[Setup]
AppId={{EB4700DE-6412-4AAB-B9F1-55DE2E66752F}
AppName=Privacy Shield Camera
AppVersion={#ReleaseVersion}
DefaultDirName={localappdata}\Programs\Privacy Shield Camera
DefaultGroupName=Privacy Shield Camera
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
DisableProgramGroupPage=yes
WizardStyle=modern
OutputDir={#InstallerDir}
OutputBaseFilename=PrivacyShieldCamera-{#ReleaseVersion}-win-x64-setup
UninstallDisplayIcon={app}\versions\{#ReleaseVersion}\PrivacyShieldCamera.exe
Compression=lzma2
SolidCompression=yes
#ifdef ReleaseSignTool
SignTool={#ReleaseSignTool}
SignedUninstaller=yes
#endif

[Files]
Source: "{#BundleDir}\*"; DestDir: "{app}\versions\{#ReleaseVersion}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Privacy Shield Camera"; Filename: "{app}\versions\{#ReleaseVersion}\PrivacyShieldCamera.exe"; WorkingDir: "{app}\versions\{#ReleaseVersion}"
