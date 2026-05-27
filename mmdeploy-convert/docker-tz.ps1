# Map host timezone to IANA name for Docker -e TZ=...
# Usage: . .\docker-tz.ps1
#        $args = @("run", "--rm") + (Get-DockerRunTimezoneArgs) + @("-v", ...)

function Get-DockerTimezone {
    if ($env:TZ) {
        return $env:TZ.Trim()
    }

    try {
        $winId = [System.TimeZoneInfo]::Local.Id
        $iana = $null
        if ([System.TimeZoneInfo]::TryConvertWindowsIdToIanaId($winId, [ref]$iana)) {
            return $iana
        }
    }
    catch {
        # Windows PowerShell 5.1 / .NET Framework — use tzutil mapping below
    }

    $winTz = $null
    try {
        if (Get-Command tzutil -ErrorAction SilentlyContinue) {
            $winTz = (tzutil /g 2>$null).Trim()
        }
    }
    catch {}

    if (-not $winTz) {
        try {
            $winTz = (Get-CimInstance Win32_TimeZone -ErrorAction Stop).StandardName
        }
        catch {}
    }

    $windowsToIana = @{
        'Pacific Standard Time'       = 'America/Los_Angeles'
        'Mountain Standard Time'      = 'America/Denver'
        'US Mountain Standard Time'   = 'America/Phoenix'
        'Central Standard Time'       = 'America/Chicago'
        'Eastern Standard Time'       = 'America/New_York'
        'Atlantic Standard Time'      = 'America/Halifax'
        'Alaskan Standard Time'       = 'America/Anchorage'
        'Hawaiian Standard Time'      = 'Pacific/Honolulu'
        'GMT Standard Time'           = 'Europe/London'
        'Greenwich Standard Time'     = 'Etc/GMT'
        'W. Europe Standard Time'     = 'Europe/Berlin'
        'Central Europe Standard Time' = 'Europe/Budapest'
        'Romance Standard Time'       = 'Europe/Paris'
        'Central European Standard Time' = 'Europe/Warsaw'
        'E. Europe Standard Time'     = 'Europe/Bucharest'
        'FLE Standard Time'           = 'Europe/Kiev'
        'GTB Standard Time'           = 'Europe/Bucharest'
        'Turkey Standard Time'        = 'Europe/Istanbul'
        'Israel Standard Time'        = 'Asia/Jerusalem'
        'Arab Standard Time'          = 'Asia/Riyadh'
        'India Standard Time'         = 'Asia/Kolkata'
        'China Standard Time'         = 'Asia/Shanghai'
        'Tokyo Standard Time'         = 'Asia/Tokyo'
        'AUS Eastern Standard Time'   = 'Australia/Sydney'
        'Cen. Australia Standard Time' = 'Australia/Adelaide'
        'W. Australia Standard Time'  = 'Australia/Perth'
        'New Zealand Standard Time'   = 'Pacific/Auckland'
    }

    if ($winTz -and $windowsToIana.ContainsKey($winTz)) {
        return $windowsToIana[$winTz]
    }

    if ($winTz) {
        Write-Warning "Unknown Windows timezone '$winTz'; container will use UTC. Set `$env:TZ to an IANA zone (e.g. America/New_York)."
    }
    return 'UTC'
}

function Get-DockerRunTimezoneArgs {
    $tz = Get-DockerTimezone
    return @('-e', "TZ=$tz")
}
