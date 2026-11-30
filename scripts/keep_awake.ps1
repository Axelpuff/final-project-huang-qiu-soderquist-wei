# Keeps Windows from idle-sleeping while this script runs (it does not override closing
# the lid or a manual sleep). Stop it with Ctrl-C or by closing its tmux window.
$api = Add-Type -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);' -Name Power -Namespace Win -PassThru
while ($true) { $api::SetThreadExecutionState(0x80000001) | Out-Null; Start-Sleep -Seconds 30 }
