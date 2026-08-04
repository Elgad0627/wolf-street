Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$ProjectDir = $PSScriptRoot
if (-not $ProjectDir) {
    $ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}

$MainPy = Join-Path $ProjectDir 'main.py'
$EnvFile = Join-Path $ProjectDir '.env'
$PidFile = Join-Path $ProjectDir 'bot.pid'
$StdoutLog = Join-Path $ProjectDir 'bot_stdout.log'
$StderrLog = Join-Path $ProjectDir 'bot_stderr.log'

function Get-PythonExe {
    $virtualEnvCandidates = @('.venv\Scripts\python.exe', 'venv\Scripts\python.exe')
    foreach ($virtualEnv in $virtualEnvCandidates) {
        $venvPython = Join-Path $ProjectDir $virtualEnv
        if (Test-Path -LiteralPath $venvPython) {
            return $venvPython
        }
    }

    $localPython = 'C:\Python314\python.exe'
    if (Test-Path -LiteralPath $localPython) {
        return $localPython
    }

    return 'python'
}

function Test-LiveTrading {
    if (-not (Test-Path -LiteralPath $EnvFile)) {
        return $false
    }

    return [bool](Select-String -LiteralPath $EnvFile -Pattern '^\s*LIVE_TRADING\s*=\s*1\s*$' -Quiet)
}

function Get-BotPid {
    if (-not (Test-Path -LiteralPath $PidFile)) {
        return $null
    }

    $raw = (Get-Content -LiteralPath $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    $pidValue = 0
    if ([int]::TryParse([string]$raw, [ref]$pidValue)) {
        return $pidValue
    }

    return $null
}

function Get-BotProcess {
    $botPid = Get-BotPid
    if (-not $botPid) {
        return $null
    }

    return Get-Process -Id $botPid -ErrorAction SilentlyContinue
}

function Confirm-LiveTrading($ActionText) {
    if (-not (Test-LiveTrading)) {
        return $true
    }

    $message = "WARNING: LIVE_TRADING=1 is enabled in .env.`r`n`r`n$ActionText can start real trading.`r`n`r`nContinue?"
    $result = [System.Windows.Forms.MessageBox]::Show(
        $message,
        'Live trading warning',
        [System.Windows.Forms.MessageBoxButtons]::YesNo,
        [System.Windows.Forms.MessageBoxIcon]::Warning
    )

    return $result -eq [System.Windows.Forms.DialogResult]::Yes
}

function Write-UiLog($Message) {
    $script:LogBox.Text = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $Message
}

function Update-Status {
    $process = Get-BotProcess
    $liveText = if (Test-LiveTrading) { 'LIVE_TRADING=1: real trading may be active' } else { 'LIVE_TRADING=0: paper/demo mode' }

    if ($process) {
        $script:StatusLabel.Text = "Bot is ON`r`nPID: $($process.Id)`r`nhttp://localhost:8000`r`n$liveText"
        $script:StatusLabel.ForeColor = [System.Drawing.Color]::FromArgb(126, 224, 138)
    } else {
        $script:StatusLabel.Text = "Bot is OFF`r`nClick START to run main.py.`r`n$liveText"
        $script:StatusLabel.ForeColor = [System.Drawing.Color]::FromArgb(255, 123, 123)
        if (Test-Path -LiteralPath $PidFile) {
            Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
        }
    }
}

function Start-Bot([bool]$SkipLiveConfirm = $false) {
    if (-not (Test-Path -LiteralPath $MainPy)) {
        Write-UiLog "main.py not found in: $ProjectDir"
        Update-Status
        return
    }

    if (Get-BotProcess) {
        Write-UiLog 'Bot is already running.'
        Update-Status
        return
    }

    if (-not $SkipLiveConfirm -and -not (Confirm-LiveTrading 'Starting the bot')) {
        Write-UiLog 'Start cancelled.'
        Update-Status
        return
    }

    $pythonExe = Get-PythonExe
    $process = Start-Process `
        -FilePath $pythonExe `
        -ArgumentList @('main.py') `
        -WorkingDirectory $ProjectDir `
        -WindowStyle Hidden `
        -RedirectStandardOutput $StdoutLog `
        -RedirectStandardError $StderrLog `
        -PassThru

    Set-Content -LiteralPath $PidFile -Value $process.Id -Encoding ASCII
    Write-UiLog "Bot started. PID: $($process.Id)"
    Start-Sleep -Milliseconds 700
    Update-Status
}

function Stop-Bot {
    $process = Get-BotProcess
    if (-not $process) {
        Write-UiLog 'Bot is already stopped.'
        Update-Status
        return
    }

    Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 700
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    Write-UiLog 'Bot stopped.'
    Update-Status
}

function Restart-Bot {
    if (-not (Confirm-LiveTrading 'Restarting the bot')) {
        Write-UiLog 'Restart cancelled.'
        Update-Status
        return
    }

    Stop-Bot
    Start-Sleep -Milliseconds 900
    Start-Bot $true
}

$Form = New-Object System.Windows.Forms.Form
$Form.Text = 'Bot Control'
$Form.Size = New-Object System.Drawing.Size(430, 360)
$Form.StartPosition = 'CenterScreen'
$Form.BackColor = [System.Drawing.Color]::FromArgb(16, 20, 24)
$Form.ForeColor = [System.Drawing.Color]::White
$Form.FormBorderStyle = 'FixedDialog'
$Form.MaximizeBox = $false

$Title = New-Object System.Windows.Forms.Label
$Title.Text = 'Bot Control'
$Title.Font = New-Object System.Drawing.Font('Segoe UI', 18, [System.Drawing.FontStyle]::Bold)
$Title.Location = New-Object System.Drawing.Point(18, 14)
$Title.Size = New-Object System.Drawing.Size(380, 34)
$Title.ForeColor = [System.Drawing.Color]::White
$Form.Controls.Add($Title)

$Hint = New-Object System.Windows.Forms.Label
$Hint.Text = 'Use this window to start, stop, restart, or open the bot.'
$Hint.Font = New-Object System.Drawing.Font('Segoe UI', 9)
$Hint.Location = New-Object System.Drawing.Point(20, 52)
$Hint.Size = New-Object System.Drawing.Size(380, 24)
$Hint.ForeColor = [System.Drawing.Color]::FromArgb(170, 183, 196)
$Form.Controls.Add($Hint)

$script:StatusLabel = New-Object System.Windows.Forms.Label
$script:StatusLabel.Font = New-Object System.Drawing.Font('Segoe UI', 10, [System.Drawing.FontStyle]::Bold)
$script:StatusLabel.Location = New-Object System.Drawing.Point(20, 84)
$script:StatusLabel.Size = New-Object System.Drawing.Size(374, 82)
$script:StatusLabel.BackColor = [System.Drawing.Color]::FromArgb(23, 30, 37)
$script:StatusLabel.Padding = New-Object System.Windows.Forms.Padding(10)
$Form.Controls.Add($script:StatusLabel)

function New-ControlButton($Text, $X, $Y, $BackColor) {
    $button = New-Object System.Windows.Forms.Button
    $button.Text = $Text
    $button.Font = New-Object System.Drawing.Font('Segoe UI', 10, [System.Drawing.FontStyle]::Bold)
    $button.Location = New-Object System.Drawing.Point($X, $Y)
    $button.Size = New-Object System.Drawing.Size(180, 42)
    $button.BackColor = $BackColor
    $button.ForeColor = [System.Drawing.Color]::FromArgb(6, 16, 20)
    $button.FlatStyle = 'Flat'
    return $button
}

$StartButton = New-ControlButton 'START' 20 180 ([System.Drawing.Color]::FromArgb(126, 224, 138))
$StopButton = New-ControlButton 'STOP' 214 180 ([System.Drawing.Color]::FromArgb(255, 123, 123))
$RestartButton = New-ControlButton 'RESTART' 20 232 ([System.Drawing.Color]::FromArgb(255, 209, 102))
$OpenButton = New-ControlButton 'OPEN SITE' 214 232 ([System.Drawing.Color]::FromArgb(124, 199, 255))

$StartButton.Add_Click({ Start-Bot })
$StopButton.Add_Click({ Stop-Bot })
$RestartButton.Add_Click({ Restart-Bot })
$OpenButton.Add_Click({
    Start-Process 'http://localhost:8000'
    Write-UiLog 'Opening http://localhost:8000'
})

$Form.Controls.Add($StartButton)
$Form.Controls.Add($StopButton)
$Form.Controls.Add($RestartButton)
$Form.Controls.Add($OpenButton)

$script:LogBox = New-Object System.Windows.Forms.Label
$script:LogBox.Text = 'Ready.'
$script:LogBox.Font = New-Object System.Drawing.Font('Segoe UI', 8)
$script:LogBox.Location = New-Object System.Drawing.Point(20, 286)
$script:LogBox.Size = New-Object System.Drawing.Size(374, 24)
$script:LogBox.ForeColor = [System.Drawing.Color]::FromArgb(200, 209, 218)
$Form.Controls.Add($script:LogBox)

$Timer = New-Object System.Windows.Forms.Timer
$Timer.Interval = 2500
$Timer.Add_Tick({ Update-Status })
$Timer.Start()

Update-Status
[void]$Form.ShowDialog()
