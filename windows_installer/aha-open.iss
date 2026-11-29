; AHA open - Windows installer (Inno Setup 6). Built by build_installer.py, which passes every /D below; do not compile by hand.
;
; This ships a pinned CPython, the gateway's wheels, `uv.exe` and the AHA open wheel (no PyTorch, no model weights). On the
; user's machine the installer unpacks that Python and builds the gateway's environment from the wheels: NOTHING is downloaded
; Engines and models are downloaded later, from the web page, after the
; user has read and accepted the licence.
;
; AppId is the upgrade key of Windows: changing it after a release gives every user TWO entries in Add/Remove Programs.

#ifndef AppVersion
  #error AppVersion is required: build with windows_installer/build_installer.py
#endif
#ifndef WheelName
  #error WheelName is required: build with windows_installer/build_installer.py
#endif
#ifndef Stage
  #error Stage is required: build with windows_installer/build_installer.py
#endif
#ifndef Root
  #error Root is required: build with windows_installer/build_installer.py
#endif
#ifndef OutDir
  #define OutDir "dist"
#endif

[Setup]
AppId={{56B3FE1F-7C37-4C1B-AF6E-9C1F28DF42B4}
AppName=AHA open
AppVersion={#AppVersion}
AppPublisher=AHA open contributors
AppPublisherURL=https://github.com/AIhugART/AHA-open-release
DefaultDirName={localappdata}\Programs\AHA open
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
; Inno 6.7 turns Windows' RedirectionGuard on for Setup by default and everything Setup starts inherits it. A guarded process may
; not follow a junction the user created, and uv's Python is reached through one (the engines' `uv venv` environments): with the guard,
; setup failed on a machine without Python (os error 448) and a gateway started from [Run] could not start a worker (os error 2).
; Setup is per-user and never elevates, so the
; guard (against a lower-privileged user redirecting an administrator's writes) protects nothing here. Observed 2026-11-28.
RedirectionGuard=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutDir}
OutputBaseFilename=AHA-Open-Setup-{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
LicenseFile={#Stage}\consent.txt
UninstallDisplayName=AHA open
CloseApplications=no
SetupLogging=yes
; `ExtractArchive` of a .zip needs the full extractor.
ArchiveExtraction=full
; The unpacked Python and the environment built from the wheels are not [Files], so Windows must be told about them.
ExtraDiskSpaceRequired=230000000

[Files]
; Needed only while installing: extracted to a temp folder by PrepareToInstall, never copied into the install folder. (A copy of uv
; ends up in <app>\venv\Scripts, next to the interpreter, where the web page looks for it.)
Source: "{#Stage}\uv.exe"; Flags: dontcopy
; Stored, not compressed, so that Setup's solid compression does the work once.
Source: "{#Stage}\python.zip"; Flags: dontcopy
; The gateway's dependencies (pinned by hash at build time) and AHA open itself.
Source: "{#Stage}\wheels\*.whl"; Flags: dontcopy
; The versions of every dependency, exported from uv.lock at build time: what was tested is what gets installed.
Source: "{#Stage}\pins.txt"; Flags: dontcopy
Source: "{#Root}\LICENSE"; DestDir: "{app}\licenses"; DestName: "AHA-open-LICENSE.txt"; Flags: ignoreversion
Source: "{#Root}\NOTICE"; DestDir: "{app}\licenses"; DestName: "AHA-open-NOTICE.txt"; Flags: ignoreversion
Source: "{#Root}\THIRD_PARTY_LICENSES.md"; DestDir: "{app}\licenses"; Flags: ignoreversion
Source: "{#Root}\windows_installer\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion
Source: "{#Stage}\licenses-python\*"; DestDir: "{app}\licenses\python"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\AHA open"; Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: "-m aha_open.cli start --gui"; WorkingDir: "{app}"; Comment: "Start AHA open and open its web page"
Name: "{autoprograms}\Stop AHA open"; Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: "-m aha_open.cli stop --gui"; WorkingDir: "{app}"; Comment: "Stop AHA open"

[Run]
Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: "-m aha_open.cli start --gui"; WorkingDir: "{app}"; Description: "Start AHA open now"; Flags: postinstall nowait skipifsilent

[UninstallRun]
; Stop the gateway (and an install it may be running) BEFORE the files are removed.
Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: "-m aha_open.cli stop --quiet"; WorkingDir: "{app}"; Flags: runhidden waituntilterminated skipifdoesntexist; RunOnceId: "StopGateway"

[UninstallDelete]
; Python and the environment are made by this script, not copied as files, so Windows does not know about them.
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\python"
Type: files; Name: "{app}\install.log"

[Code]
function Quote(S: String): String;
begin
  Result := '"' + S + '"';
end;

function LogPath(): String;
begin
  Result := ExpandConstant('{app}\install.log');
end;

function LogText(): String;
var
  Raw: AnsiString;
begin
  if LoadStringFromFile(LogPath(), Raw) then
    Result := Lowercase(String(Raw))
  else
    Result := '';
end;

function Has(const Haystack, Needle: String): Boolean;
begin
  Result := Pos(Needle, Haystack) > 0;
end;

{ One sentence the person can act on; different causes get different sentences. Nothing here is downloaded, so the connection is
  never the reason. }
function Explain(): String;
var
  Log: String;
begin
  Log := LogText();
  if Has(Log, 'os error 112') or Has(Log, 'no space left') or Has(Log, 'not enough space') or Has(Log, 'disk is full') then
    Result := 'There is not enough free disk space. Free some space, then run this installer again.'
  else if Has(Log, 'access is denied') or Has(Log, 'os error 5') then
    Result := 'Windows refused to write to the install folder. Close AHA open (Start menu, Stop AHA open) or pick a folder '
      + 'you own, then run this installer again.'
  else
    Result := 'The Python environment could not be prepared. An antivirus that blocks new programs is a common reason.';
  Result := Result + #13#10#13#10 + 'Details: ' + LogPath();
end;

var
  ResultCode: Integer;

function Step(const Caption, CommandLine: String): Boolean;
var
  Code: Integer;
begin
  WizardForm.PreparingLabel.Caption := Caption;
  Result := Exec(ExpandConstant('{cmd}'), '/C "' + CommandLine + ' >> ' + Quote(LogPath()) + ' 2>&1"',
                 ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
end;

function Unpack(const Archive, Folder: String): Boolean;
begin
  WizardForm.PreparingLabel.Caption := 'Unpacking Python...';
  Result := True;
  try
    if not ForceDirectories(Folder) then
      RaiseException('access is denied: ' + Folder);
    ExtractArchive(Archive, Folder, '', True, nil);
  except
    SaveStringToFile(LogPath(), AnsiString(GetExceptionMessage + #13#10), True);
    Result := False;
  end;
end;

{ The Python environment is built HERE, before anything is copied or registered, and not after the files: a failure raised in
  CurStepChanged(ssPostInstall) is only logged by Setup, which then finishes with exit code 0 and leaves a half-installed program
  registered in Add/Remove Programs (observed 2026-11-24). A non-empty result from PrepareToInstall cancels cleanly instead. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Uv, Wheel, Pins, Home, Venv, Py: String;
begin
  Result := '';
  ForceDirectories(ExpandConstant('{app}'));
  DeleteFile(LogPath());
  ExtractTemporaryFile('uv.exe');
  ExtractTemporaryFile('python.zip');
  ExtractTemporaryFile('pins.txt');
  ExtractTemporaryFiles('*.whl');
  Uv := ExpandConstant('{tmp}\uv.exe');
  Wheel := ExpandConstant('{tmp}\{#WheelName}');
  Pins := ExpandConstant('{tmp}\pins.txt');
  Home := ExpandConstant('{app}\python');
  Venv := ExpandConstant('{app}\venv');
  Py := Venv + '\Scripts\python.exe';
  { An upgrade or a repair: stop the running gateway and rebuild Python and the environment from scratch (the user's data is
    elsewhere, and the engines have their own copy of Python there). }
  if FileExists(Venv + '\Scripts\pythonw.exe') then
    Exec(Venv + '\Scripts\pythonw.exe', '-m aha_open.cli stop --quiet', ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, ResultCode);
  if DirExists(Venv) then
    DelTree(Venv, True, True, True);
  if DirExists(Home) then
    DelTree(Home, True, True, True);
  { The bundled Python makes the environment itself. Not `uv venv`, which has written a console program as `pythonw.exe`, so that
    every shortcut opened a terminal window (observed 2026-11-28). }
  if not Unpack(ExpandConstant('{tmp}\python.zip'), Home) then
    Result := Explain()
  else if not Step('Preparing Python...', Quote(Home + '\python.exe') + ' -I -m venv --without-pip ' + Quote(Venv)) then
    Result := Explain()
  else if not FileCopy(Uv, Venv + '\Scripts\uv.exe', False) then
    Result := 'Could not copy uv into the Python environment.' + #13#10#13#10 + 'Details: ' + LogPath()
  else if not Step('Installing AHA open...', Quote(Uv) + ' pip install --no-config --no-cache --offline --no-index --find-links ' + Quote(ExpandConstant('{tmp}')) + ' --python ' + Quote(Py) + ' --constraint ' + Quote(Pins) + ' ' + Quote(Wheel + '[download]')) then
    Result := Explain()
  else if not Step('Creating your settings...', Quote(Py) + ' -I -m aha_open.cli init --profile local') then
    Result := Explain();
  if Result <> '' then
  begin
    DelTree(Venv, True, True, True);  { never leave a half-built environment behind; install.log stays for the details }
    DelTree(Home, True, True, True);
  end;
end;

function DataDir(): String;
begin
  Result := GetEnv('AHA_OPEN_DATA_DIR');
  if Result = '' then
    Result := ExpandConstant('{localappdata}\AHA-open');
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep <> usPostUninstall then
    Exit;
  { Default is to KEEP: the model is about 18 GB and re-downloading it is the expensive mistake. A silent uninstall keeps it too. }
  if DirExists(DataDir()) then
    if SuppressibleMsgBox('Also delete your downloaded models, settings and generated images?' + #13#10#13#10 + DataDir()
                          + #13#10#13#10 + 'Choose No to keep them (re-downloading a model takes a long time).',
                          mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
      DelTree(DataDir(), True, True, True);
end;
