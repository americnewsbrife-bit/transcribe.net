Option Explicit
Dim sh, fso, dir, url, i, pf86, pf, local, candidates, c, opened

Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
url = "http://127.0.0.1:8765"

Function IsUp()
  Dim http
  IsUp = False
  On Error Resume Next
  Set http = CreateObject("MSXML2.ServerXMLHTTP.6.0")
  http.setTimeouts 800, 800, 800, 800
  http.open "GET", url & "/api/health", False
  http.send
  If Err.Number = 0 Then
    If http.Status = 200 Then IsUp = True
  End If
  On Error GoTo 0
End Function

If Not fso.FileExists(dir & "\venv\Scripts\python.exe") Then
  MsgBox "First-time setup is needed. Double-click run.bat once (it installs everything), then use this launcher.", 64, "Transcriber"
  WScript.Quit
End If

If Not IsUp() Then
  sh.CurrentDirectory = dir
  sh.Environment("Process")("NO_BROWSER") = "1"
  sh.Environment("Process")("AUTO_QUIT") = "1"
  sh.Run """" & dir & "\venv\Scripts\python.exe"" """ & dir & "\app.py""", 0, False
  For i = 1 To 90
    WScript.Sleep 500
    If IsUp() Then Exit For
  Next
End If

If Not IsUp() Then
  MsgBox "Transcriber could not start. Double-click run.bat to see the error message.", 48, "Transcriber"
  WScript.Quit
End If

pf86 = sh.ExpandEnvironmentStrings("%ProgramFiles(x86)%")
pf = sh.ExpandEnvironmentStrings("%ProgramFiles%")
local = sh.ExpandEnvironmentStrings("%LocalAppData%")
candidates = Array( _
  pf86 & "\Microsoft\Edge\Application\msedge.exe", _
  pf & "\Microsoft\Edge\Application\msedge.exe", _
  pf & "\Google\Chrome\Application\chrome.exe", _
  pf86 & "\Google\Chrome\Application\chrome.exe", _
  local & "\Google\Chrome\Application\chrome.exe")

opened = False
For Each c In candidates
  If fso.FileExists(c) Then
    sh.Run """" & c & """ --app=" & url & " --window-size=1180,900", 1, False
    opened = True
    Exit For
  End If
Next
If Not opened Then sh.Run url