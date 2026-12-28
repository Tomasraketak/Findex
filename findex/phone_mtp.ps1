# Findex - helper for reading a phone connected by USB cable (MTP, "File transfer" mode)
# through Windows Explorer (Shell.Application).
#
# READ-ONLY towards the phone: this script can only list devices, walk folders and COPY files
# (Folder.CopyHere). There is no command that deletes, moves or renames anything on the phone.
#
# Protocol: one JSON command per line on stdin, JSON messages (one per line) on stdout.
# The last message for every command contains "done": true. Non-ASCII characters are escaped
# (\uXXXX), so the output is plain ASCII regardless of console code page.
# This file must stay ASCII-only (Windows PowerShell 5.1 reads BOM-less scripts as ANSI).

$ErrorActionPreference = 'Stop'
# Output is escaped to ASCII and commands arrive as ASCII JSON, so the console code page does not
# matter. Setting it can fail when the process runs without a console window - ignore that.
$utf8 = New-Object System.Text.UTF8Encoding $false
try { [Console]::OutputEncoding = $utf8 } catch { }
try { [Console]::InputEncoding = $utf8 } catch { }

$shell = New-Object -ComObject Shell.Application
$script:items = @{}
$script:nextId = 0
$script:hideExt = 1
try {
    $hk = Get-ItemProperty -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\Advanced' -Name 'HideFileExt' -ErrorAction SilentlyContinue
    if ($hk -ne $null -and $hk.HideFileExt -ne $null) { $script:hideExt = [int]$hk.HideFileExt }
} catch { $script:hideExt = 1 }
$script:lastDest = ''
$script:lastNs = $null

function Send($obj) {
    $json = ConvertTo-Json -InputObject $obj -Compress -Depth 8
    $json = [regex]::Replace($json, '[^\x00-\x7F]', { param($m) '\u{0:x4}' -f [int][char]$m.Value })
    [Console]::Out.WriteLine($json)
    [Console]::Out.Flush()
}

function Get-Prop($it, [string]$name) {
    try { return $it.ExtendedProperty($name) } catch { return $null }
}

function Test-DeviceItem($it) {
    $p = [string]$it.Path
    if (-not $p.StartsWith('::')) { return $false }
    return ($p.Contains('\\?\') -or $p.ToLowerInvariant().Contains('usb#'))
}

function Get-Devices {
    $out = New-Object System.Collections.ArrayList
    $pc = $shell.Namespace(17)
    if (-not $pc) { return ,$out }
    foreach ($it in $pc.Items()) {
        if (-not (Test-DeviceItem $it)) { continue }
        $storages = New-Object System.Collections.ArrayList
        try {
            foreach ($st in $it.GetFolder.Items()) {
                if ($st.IsFolder) { [void]$storages.Add(@{ name = [string]$st.Name }) }
            }
        } catch { }
        [void]$out.Add(@{ name = [string]$it.Name; path = [string]$it.Path; type = [string]$it.Type; storages = $storages })
    }
    return ,$out
}

function Find-Device([string]$path, [string]$name) {
    $pc = $shell.Namespace(17)
    $byName = $null
    foreach ($it in $pc.Items()) {
        if (-not (Test-DeviceItem $it)) { continue }
        if ([string]$it.Path -eq $path) { return $it }
        if ([string]$it.Name -eq $name) { $byName = $it }
    }
    return $byName
}

function Invoke-Scan($cmd) {
    $dev = Find-Device ([string]$cmd.device) ([string]$cmd.device_name)
    if (-not $dev) { throw 'DEVICE_NOT_FOUND' }
    $root = $null
    foreach ($st in $dev.GetFolder.Items()) {
        if ([string]$st.Name -eq [string]$cmd.storage) { $root = $st; break }
    }
    if (-not $root) { throw 'STORAGE_NOT_FOUND' }

    $exts = New-Object 'System.Collections.Generic.HashSet[string]'
    foreach ($e in $cmd.exts) { [void]$exts.Add(([string]$e).ToLowerInvariant()) }

    # Files that Findex already has: only their names are read (size and date need extra slow calls)
    $known = New-Object 'System.Collections.Generic.HashSet[string]'
    if ($cmd.known_file) {
        foreach ($k in [System.IO.File]::ReadAllLines([string]$cmd.known_file, $utf8)) { [void]$known.Add($k) }
    }
    # Optional: walk only these folders (used when an interrupted import reconnects)
    $only = $null
    $walk = New-Object 'System.Collections.Generic.HashSet[string]'
    if ($cmd.only -ne $null) {
        $only = New-Object 'System.Collections.Generic.HashSet[string]'
        foreach ($o in $cmd.only) {
            [void]$only.Add([string]$o)
            $part = ''
            foreach ($seg in ([string]$o).Split('/')) {
                if ($part) { $part = $part + '/' + $seg } else { $part = $seg }
                [void]$walk.Add($part)
            }
        }
    }

    $stack = New-Object System.Collections.Stack
    $stack.Push(@($root.GetFolder, ''))
    $batch = New-Object System.Collections.ArrayList
    $dirs = 0
    $count = 0
    while ($stack.Count -gt 0) {
        $pair = $stack.Pop()
        $folder = $pair[0]
        $rel = [string]$pair[1]
        $dirs++
        # A phone sometimes returns only a part of a big folder (or fails in the middle). Read the folder
        # again until everything the phone reports was seen; what still fails is reported, never hidden.
        $seen = New-Object 'System.Collections.Generic.HashSet[string]'
        $raw = 0
        $expect = 0
        $bad = 0
        $wantFilesHere = ($only -eq $null -or $only.Contains($rel))
        for ($try = 0; $try -lt 3; $try++) {
            if ($try -gt 0) { Start-Sleep -Milliseconds (700 * $try) }
            $raw = 0
            $bad = 0
            $failed = $false
            try {
                foreach ($it in $folder.Items()) {
                    $raw++
                    try {
                        if ($it.IsFolder) {
                            $name = [string]$it.Name
                            if (-not $name) { $name = [string](Get-Prop $it 'System.FileName') }
                            if (-not $name) { $bad++; continue }
                            if ($seen.Contains($name)) { continue }
                            [void]$seen.Add($name)
                            if ($name.StartsWith('.')) { continue }
                            if ($rel) { $childRel = $rel + '/' + $name } else { $childRel = $name }
                            $low = $childRel.ToLowerInvariant()
                            if ($low -ne 'android/data' -and $low -ne 'android/obb' -and ($only -eq $null -or $walk.Contains($childRel))) {
                                $stack.Push(@($it.GetFolder, $childRel))
                            }
                            continue
                        }
                        if (-not $wantFilesHere) { continue }
                        $rawName = [string]$it.Name
                        if ($rawName.StartsWith('.')) { [void]$seen.Add($rawName); continue }
                        $name = ''
                        if ($rawName) {
                            if ($script:hideExt -eq 0) {
                                $name = $rawName
                            } else {
                                if ($rel) { $candRel = $rel + '/' + $rawName } else { $candRel = $rawName }
                                if ($known.Contains($candRel)) { $name = $rawName }
                            }
                        }
                        if (-not $name) {
                            $name = [string](Get-Prop $it 'System.FileName')
                            if (-not $name) { $name = $rawName }
                        }
                        if (-not $name) { $bad++; continue }
                        if ($seen.Contains($name)) { continue }
                        [void]$seen.Add($name)
                        if ($name.StartsWith('.')) { continue }
                        if ($rel) { $childRel = $rel + '/' + $name } else { $childRel = $name }
                        $dot = $name.LastIndexOf('.')
                        if ($dot -lt 0) { continue }
                        if (-not $exts.Contains($name.Substring($dot).ToLowerInvariant())) { continue }
                        $id = [string]$script:nextId
                        $script:nextId++
                        $script:items[$id] = $it
                        if ($known.Contains($childRel)) {
                            [void]$batch.Add(@{ i = $id; p = $childRel; k = 1 })
                        } else {
                            $size = [int64]-1
                            try {
                                $sz = Get-Prop $it 'System.Size'
                                if ($sz -eq $null) { $sz = $it.Size }
                                if ($sz -ne $null) { $size = [int64]$sz }
                            } catch { $size = [int64]-1 }
                            $t = [int64]0
                            try {
                                $dt = Get-Prop $it 'System.DateModified'
                                if ($dt -eq $null) { $dt = $it.ModifyDate }
                                if ($dt -is [datetime]) { $t = ([DateTimeOffset]$dt.ToUniversalTime()).ToUnixTimeSeconds() }
                            } catch { $t = [int64]0 }
                            [void]$batch.Add(@{ i = $id; p = $childRel; s = $size; t = $t })
                        }
                        $count++
                        if ($batch.Count -ge 200) {
                            Send @{ f = $batch; dirs = $dirs; n = $count }
                            $batch = New-Object System.Collections.ArrayList
                        }
                    } catch { $bad++ }
                }
            } catch { $failed = $true }
            # Ask for the count only now: meanwhile the phone had time to list the whole folder
            try { $expect = [Math]::Max($raw, [int]$folder.Items().Count) } catch { $failed = $true }
            if (-not $failed -and $bad -eq 0 -and $raw -ge $expect) { break }
        }
        if ($failed -or $bad -gt 0 -or $raw -lt $expect) {
            Send @{ bad = $rel; got = $seen.Count; expect = $expect; dirs = $dirs; n = $count }
        }
        if (($dirs % 25) -eq 0) { Send @{ dirs = $dirs; n = $count } }
    }
    if ($batch.Count -gt 0) { Send @{ f = $batch; dirs = $dirs; n = $count } }
    Send @{ done = $true; dirs = $dirs; n = $count }
}

function Invoke-Copy($cmd) {
    $it = $script:items[[string]$cmd.id]
    if (-not $it) { throw 'UNKNOWN_ITEM' }
    $dest = [string]$cmd.dest
    if ($script:lastDest -ne $dest -or -not $script:lastNs) {
        $script:lastNs = $shell.Namespace($dest)
        $script:lastDest = $dest
    }
    if (-not $script:lastNs) {
        $script:lastDest = ''
        throw 'BAD_DESTINATION'
    }
    # 4 = no progress UI, 16 = yes to all, 512 = no mkdir confirm, 1024 = no error UI.
    # CopyHere copies (never moves); the caller waits until the file is complete.
    try {
        $script:lastNs.CopyHere($it, 1556)
    } catch {
        $script:lastNs = $null
        $script:lastDest = ''
        throw
    }
    Send @{ done = $true }
}

Send @{ ready = $true }
while ($true) {
    $line = [Console]::In.ReadLine()
    if ($line -eq $null) { break }
    if (-not $line.Trim()) { continue }
    try {
        $cmd = ConvertFrom-Json -InputObject $line
        switch ([string]$cmd.cmd) {
            'devices' { Send @{ done = $true; devices = (Get-Devices) } }
            'scan' { Invoke-Scan $cmd }
            'copy' { Invoke-Copy $cmd }
            'quit' { Send @{ done = $true }; exit 0 }
            default { Send @{ done = $true; error = 'UNKNOWN_COMMAND' } }
        }
    } catch {
        Send @{ done = $true; error = [string]$_.Exception.Message }
    }
}
