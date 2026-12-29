; Instalador de Windows. Uso, después de PyInstaller: iscc /DVersion=0.6.4 empaquetado\instalador.iss
; Se instala para el usuario actual y no pide permisos de administrador.
#ifndef Version
  #define Version "0.0.0"
#endif

; Windows guarda los iconos por el nombre de su archivo: al cambiar el logo hay que cambiar este nombre,
; o el acceso directo sigue mostrando el anterior.
#define Icono "myon-x-062.ico"

[Setup]
AppId={{6D0C7B0E-5B0B-4B62-9C57-3B8E7F2D8A41}
AppName=Myon-X
AppVersion={#Version}
AppPublisher=Solver FEM
DefaultDirName={autopf}\Myon-X
DefaultGroupName=Myon-X
; Hasta la versión 0.3.0 el programa se llamaba "Análisis estructural".
UsePreviousGroup=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=Myon-X-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
SetupIconFile=..\recursos\logo.ico
UninstallDisplayIcon={app}\{#Icono}
; Avisa a Windows para que vuelva a leer los iconos.
ChangesAssociations=yes
CloseApplications=yes

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "escritorio"; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
; Al actualizar no quedan bibliotecas de la versión anterior.
Type: filesandordirs; Name: "{app}\_internal"
; Restos del nombre anterior.
Type: files; Name: "{app}\myon-x-*.ico"
Type: files; Name: "{app}\Estructural App.exe"
Type: files; Name: "{app}\estructural.exe"
Type: filesandordirs; Name: "{userprograms}\Análisis estructural"
Type: files; Name: "{userdesktop}\Análisis estructural.lnk"

[Files]
Source: "..\recursos\logo.ico"; DestDir: "{app}"; DestName: "{#Icono}"; Flags: ignoreversion
Source: "..\dist\Myon-X\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\Myon-X"; Filename: "{app}\Myon-X.exe"; IconFilename: "{app}\{#Icono}"
Name: "{userdesktop}\Myon-X"; Filename: "{app}\Myon-X.exe"; IconFilename: "{app}\{#Icono}"; Tasks: escritorio

[Run]
Filename: "{app}\Myon-X.exe"; Description: "{cm:LaunchProgram,Myon-X}"; Flags: nowait postinstall skipifsilent
