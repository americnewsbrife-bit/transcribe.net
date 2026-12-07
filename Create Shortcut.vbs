Option Explicit
Dim sh, fso, dir

Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)

Sub MakeLink(folder)
  Dim l
  Set l = sh.CreateShortcut(folder & "\Transcriber.lnk")
  l.TargetPath = sh.ExpandEnvironmentStrings("%SystemRoot%") & "\System32\wscript.exe"
  l.Arguments = """" & dir & "\Transcriber.vbs"""
  l.WorkingDirectory = dir
  l.IconLocation = dir & "\icon.ico"
  l.Description = "Video Transcriber"
  l.Save
End Sub

MakeLink sh.SpecialFolders("Desktop")
MakeLink sh.SpecialFolders("Programs")
MsgBox "Done. The Transcriber icon is now on your Desktop and in the Start menu." & vbCrLf & "Right-click it and choose Pin to taskbar if you want it there.", 64, "Transcriber"