; Instalador de Windows. Uso, después de PyInstaller: iscc /DVersion=0.3.0 empaquetado\instalador.iss
; Se instala para el usuario actual y no pide permisos de administrador.
#ifndef Version
  #define Version "0.0.0"
#endif

[Setup]
AppId={{6D0C7B0E-5B0B-4B62-9C57-3B8E7F2D8A41}
AppName=Análisis estructural
AppVersion={#Version}
AppPublisher=Solver FEM
DefaultDirName={autopf}\Analisis estructural
DefaultGroupName=Análisis estructural
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=instalar-analisis-estructural
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\Estructural App.exe
CloseApplications=yes

[Languages]
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "escritorio"; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
; Al actualizar no quedan bibliotecas de la versión anterior.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\Estructural\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\Análisis estructural"; Filename: "{app}\Estructural App.exe"
Name: "{userdesktop}\Análisis estructural"; Filename: "{app}\Estructural App.exe"; Tasks: escritorio

[Run]
Filename: "{app}\Estructural App.exe"; Description: "{cm:LaunchProgram,Análisis estructural}"; Flags: nowait postinstall skipifsilent
