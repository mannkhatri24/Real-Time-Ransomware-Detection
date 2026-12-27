/*
    LW-AIBRDM YARA Rules
    Detects malicious patterns in any file type
    Completely offline - no API needed
*/

rule EICAR_Test_File {
    meta:
        description = "EICAR antivirus test file"
        severity    = "CRITICAL"
        category    = "test"
    strings:
        $eicar = "X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    condition:
        $eicar
}

rule Ransomware_Note_Keywords {
    meta:
        description = "Ransomware note keywords found in file"
        severity    = "HIGH"
        category    = "ransomware"
    strings:
        $kw1  = "your files have been encrypted"   nocase
        $kw2  = "your files are encrypted"         nocase
        $kw3  = "bitcoin"                          nocase
        $kw4  = "pay ransom"                       nocase
        $kw5  = "decrypt your files"               nocase
        $kw6  = "unique decryption key"            nocase
        $kw7  = "all your files"                   nocase
        $kw8  = "pay to recover"                   nocase
        $kw9  = "your data has been encrypted"     nocase
        $kw10 = "HOW TO RECOVER"                   nocase
        $kw11 = "HOW TO DECRYPT"                   nocase
        $kw12 = "RECOVERY INSTRUCTIONS"            nocase
        $kw13 = "your personal id"                 nocase
        $kw14 = "send bitcoin"                     nocase
        $kw15 = "tor browser"                      nocase
    condition:
        2 of them
}

rule Ransomware_Extension_Change {
    meta:
        description = "File contains ransomware extension patterns"
        severity    = "HIGH"
        category    = "ransomware"
    strings:
        $ext1 = ".locked"    nocase
        $ext2 = ".encrypted" nocase
        $ext3 = ".crypto"    nocase
        $ext4 = ".crypt"     nocase
        $ext5 = ".enc"       nocase
        $ext6 = ".cerber"    nocase
        $ext7 = ".locky"     nocase
        $ext8 = ".zepto"     nocase
        $ext9 = ".thor"      nocase
    condition:
        2 of them
}

rule Malicious_PowerShell {
    meta:
        description = "Malicious PowerShell patterns"
        severity    = "HIGH"
        category    = "script"
    strings:
        $ps1 = "IEX"                         nocase
        $ps2 = "Invoke-Expression"           nocase
        $ps3 = "DownloadString"              nocase
        $ps4 = "FromBase64String"            nocase
        $ps5 = "bypass"                      nocase
        $ps6 = "-EncodedCommand"             nocase
        $ps7 = "Invoke-WebRequest"           nocase
        $ps8 = "Start-Process"               nocase
        $ps9 = "Hidden"                      nocase
        $ps10 = "Net.WebClient"              nocase
    condition:
        3 of them
}

rule Malicious_Batch_Script {
    meta:
        description = "Malicious batch script patterns"
        severity    = "HIGH"
        category    = "script"
    strings:
        $b1 = "vssadmin delete shadows"   nocase
        $b2 = "bcdedit /set"              nocase
        $b3 = "wbadmin delete"            nocase
        $b4 = "cipher /w"                 nocase
        $b5 = "del /f /s /q"              nocase
        $b6 = "format c:"                 nocase
        $b7 = "net stop"                  nocase
        $b8 = "taskkill /f"               nocase
        $b9 = "reg delete"                nocase
    condition:
        2 of them
}

rule Malicious_URL_Patterns {
    meta:
        description = "Suspicious URL or C2 patterns in file"
        severity    = "MEDIUM"
        category    = "network"
    strings:
        $u1 = "tor2web"    nocase
        $u2 = ".onion"     nocase
        $u3 = "pastebin.com/raw" nocase
        $u4 = "bit.ly/"    nocase
        $u5 = "cmd.exe /c" nocase
        $u6 = "powershell -w hidden" nocase
    condition:
        1 of them
}

rule Suspicious_VBScript {
    meta:
        description = "Suspicious VBScript patterns"
        severity    = "HIGH"
        category    = "script"
    strings:
        $v1 = "WScript.Shell"            nocase
        $v2 = "CreateObject"             nocase
        $v3 = "Shell.Application"        nocase
        $v4 = "XMLHTTP"                  nocase
        $v5 = "Scripting.FileSystemObject" nocase
        $v6 = "WScript.Sleep"            nocase
    condition:
        2 of them
}

rule Crypto_Miner_Patterns {
    meta:
        description = "Cryptocurrency miner patterns"
        severity    = "HIGH"
        category    = "miner"
    strings:
        $m1 = "stratum+tcp"   nocase
        $m2 = "mining pool"   nocase
        $m3 = "xmrig"         nocase
        $m4 = "monero"        nocase
        $m5 = "hashrate"      nocase
        $m6 = "cryptonight"   nocase
    condition:
        2 of them
}

rule Shadow_Copy_Deletion {
    meta:
        description = "Shadow copy deletion attempt"
        severity    = "CRITICAL"
        category    = "ransomware"
    strings:
        $s1 = "vssadmin"                nocase
        $s2 = "delete shadows"          nocase
        $s3 = "Win32_ShadowCopy"        nocase
        $s4 = "DisableRealtimeMonitoring" nocase
    condition:
        any of them
}

rule Keylogger_Patterns {
    meta:
        description = "Keylogger related patterns"
        severity    = "HIGH"
        category    = "spyware"
    strings:
        $k1 = "GetAsyncKeyState" nocase
        $k2 = "SetWindowsHookEx" nocase
        $k3 = "keylog"           nocase
        $k4 = "keystroke"        nocase
    condition:
        1 of them
}