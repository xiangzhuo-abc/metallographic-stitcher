#ifndef MyAppVersion
  #define MyAppVersion "2.0.0"
#endif

[Setup]
AppId={{B7F4E2A9-5C1D-4E83-9A6B-3D2F8E1C4A70}
AppName=金相显微拼图工作台
AppVersion={#MyAppVersion}
AppVerName=金相显微拼图工作台 {#MyAppVersion}
AppPublisher=xiangzhuo-abc
AppPublisherURL=https://github.com/xiangzhuo-abc/metallographic-stitcher
AppSupportURL=https://github.com/xiangzhuo-abc/metallographic-stitcher/releases
DefaultDirName={autopf}\金相显微拼图工作台
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
OutputDir=release
OutputBaseFilename=金相显微拼图工作台_安装版
SetupIconFile=app_icon.ico
UninstallDisplayIcon={app}\金相显微拼图工作台.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "chinese"; MessagesFile: "compiler:Default.isl"

[Messages]
SetupAppTitle=安装
SetupWindowTitle=安装 - 金相显微拼图工作台 {#MyAppVersion}
UninstallAppTitle=卸载
UninstallAppFullTitle=卸载 %1
InformationTitle=提示
ConfirmTitle=确认
ErrorTitle=错误
SetupAppRunningError=安装程序检测到 %1 正在运行。%n%n请先关闭所有相关窗口，然后点击“确定”继续，或点击“取消”退出。
UninstallAppRunningError=卸载程序检测到 %1 正在运行。%n%n请先关闭所有相关窗口，然后点击“确定”继续，或点击“取消”退出。
ButtonBack=< 上一步(&B)
ButtonNext=下一步(&N) >
ButtonInstall=安装(&I)
ButtonOK=确定
ButtonCancel=取消
ButtonYes=是(&Y)
ButtonYesToAll=全部是(&A)
ButtonNo=否(&N)
ButtonNoToAll=全部否(&O)
ButtonFinish=完成(&F)
ButtonBrowse=浏览(&R)...
ButtonWizardBrowse=浏览(&R)...
ButtonNewFolder=新建文件夹(&M)
ClickNext=点击“下一步”继续，或点击“取消”退出安装。
BrowseDialogTitle=选择文件夹
BrowseDialogLabel=请在下方列表中选择一个文件夹，然后点击“确定”。
NewFolderName=新建文件夹
WelcomeLabel1=欢迎使用 金相显微拼图工作台 安装向导
WelcomeLabel2=将在您的计算机上安装 金相显微拼图工作台 {#MyAppVersion}。%n%n本软件支持当前用户无管理员权限安装，后续可直接在软件内一键更新。
WizardSelectDir=选择安装位置
SelectDirDesc=您想将 金相显微拼图工作台 安装在何处？
SelectDirLabel3=安装程序将把 金相显微拼图工作台 安装到以下文件夹中。
SelectDirBrowseLabel=点击“下一步”继续，如需更改目录请点击“浏览”。
DiskSpaceGBLabel=至少需要 [gb] GB 可用磁盘空间。
DiskSpaceMBLabel=至少需要 [mb] MB 可用磁盘空间。
ErrorCreatingDir=安装程序无法创建目录“%1”
DirExistsTitle=目录已存在
DirExists=目录：%n%n%1%n%n已存在。是否仍要安装到此目录？
DirDoesntExistTitle=目录不存在
DirDoesntExist=目录：%n%n%1%n%n不存在。是否立即创建该目录？
WizardPreparing=准备安装
PreparingDesc=安装程序正准备在您的计算机上安装 [name]。
ApplicationsFound=以下程序正在占用需要更新的文件，建议允许安装程序自动关闭它们。
CloseApplications=自动关闭相关程序(&A)
DontCloseApplications=不关闭相关程序(&D)
ErrorCloseApplications=安装程序无法自动关闭所有相关程序，建议先手动关闭后再继续。
WizardSelectTasks=选择附加任务
SelectTasksDesc=您希望执行哪些附加任务？
SelectTasksLabel2=请选择在安装 [name] 时要执行的附加任务，然后点击“下一步”。
WizardReady=准备安装
ReadyLabel1=安装程序已准备好在您的计算机上安装 金相显微拼图工作台。
ReadyLabel2a=点击“安装”开始安装，或点击“上一步”检查或修改设置。
ReadyLabel2b=点击“安装”开始安装。
ReadyMemoDir=目标位置：
ReadyMemoTasks=附加任务：
WizardInstalling=正在安装
InstallingLabel=正在将 [name] 安装到您的计算机，请稍候。
StatusClosingApplications=正在关闭相关程序...
StatusCreateDirs=正在创建目录...
StatusExtractFiles=正在释放文件...
StatusCreateIcons=正在创建快捷方式...
StatusSavingUninstall=正在写入卸载信息...
StatusRunProgram=正在完成安装...
StatusRollback=正在回滚更改...
FinishedHeadingLabel=已完成 金相显微拼图工作台 安装
FinishedLabelNoIcons=金相显微拼图工作台 已安装在您的计算机上。
FinishedLabel=金相显微拼图工作台 已安装在您的计算机上，可通过快捷方式启动。
ClickFinish=点击“完成”退出安装程序。
ExitSetupTitle=退出安装程序
ExitSetupMessage=安装尚未完成。如果现在退出，将不会安装该程序。%n%n确定要退出安装程序吗？
ConfirmUninstall=确定要彻底卸载 %1 及其所有组件吗？
UninstallStatusLabel=正在从计算机移除 %1，请稍候。
UninstalledAll=%1 已成功从您的计算机中移除。
UninstalledMost=%1 卸载完成。%n%n部分残留项目可手动删除。
WizardUninstalling=正在卸载
StatusUninstalling=正在卸载 %1...

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务："

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "release\金相显微拼图工作台\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\金相显微拼图工作台"; Filename: "{app}\金相显微拼图工作台.exe"
Name: "{autodesktop}\金相显微拼图工作台"; Filename: "{app}\金相显微拼图工作台.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\金相显微拼图工作台.exe"; Description: "立即启动 金相显微拼图工作台"; Flags: nowait postinstall skipifsilent
