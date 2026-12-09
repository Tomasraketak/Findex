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
        $list = $null
        try { $list = $folder.Items() } catch { continue }
        foreach ($it in $list) {
            $name = [string](Get-Prop $it 'System.FileName')
            if (-not $name) { $name = [string]$it.Name }
            if (-not $name -or $name.StartsWith('.')) { continue }
            if ($rel) { $childRel = $rel + '/' + $name } else { $childRel = $name }
            if ($it.IsFolder) {
                $low = $childRel.ToLowerInvariant()
                if ($low -eq 'android/data' -or $low -eq 'android/obb') { continue }
                try { $stack.Push(@($it.GetFolder, $childRel)) } catch { }
                continue
            }
            $dot = $name.LastIndexOf('.')
            if ($dot -lt 0) { continue }
            if (-not $exts.Contains($name.Substring($dot).ToLowerInvariant())) { continue }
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
            $id = [string]$script:nextId
            $script:nextId++
            $script:items[$id] = $it
            [void]$batch.Add(@{ i = $id; p = $childRel; s = $size; t = $t })
            $count++
            if ($batch.Count -ge 200) {
                Send @{ f = $batch; dirs = $dirs; n = $count }
                $batch = New-Object System.Collections.ArrayList
            }
        }
        if (($dirs % 25) -eq 0) { Send @{ dirs = $dirs; n = $count } }
    }
    if ($batch.Count -gt 0) { Send @{ f = $batch; dirs = $dirs; n = $count } }
    Send @{ done = $true; dirs = $dirs; n = $count }
}

function Invoke-Copy($cmd) {
    $it = $script:items[[string]$cmd.id]
    if (-not $it) { throw 'UNKNOWN_ITEM' }
    $ns = $shell.Namespace([string]$cmd.dest)
    if (-not $ns) { throw 'BAD_DESTINATION' }
    # 4 = no progress UI, 16 = yes to all, 512 = no mkdir confirm, 1024 = no error UI.
    # CopyHere copies (never moves); the caller waits until the file is complete.
    $ns.CopyHere($it, 1556)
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
