# Read base64 images from stdin, one per line, and answer each with one line of
# JSON. Staying alive avoids paying PowerShell's start-up cost on every read.

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$stage = 'load WinRT types'

$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType = WindowsRuntime]

$script:AsTaskGeneric = ([System.WindowsRuntimeSystemExtensions]).GetMethods() |
    Where-Object {
        $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and
        $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    } | Select-Object -First 1
if ($null -eq $script:AsTaskGeneric) {
    throw 'Could not find the Windows Runtime AsTask bridge.'
}

function Wait-WinRT([object]$Operation, [type]$ResultType) {
    $method = $script:AsTaskGeneric.MakeGenericMethod($ResultType)
    $task = $method.Invoke($null, @($Operation))
    return $task.GetAwaiter().GetResult()
}

$stage = 'create OCR engine'
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {
    throw 'Windows OCR has no recognizer for the current user languages.'
}

function Read-Image([string]$ImageData) {
$stage = 'open image stream'
Write-Verbose $stage
$netStream = New-Object System.IO.MemoryStream (,[System.Convert]::FromBase64String($ImageData))
$stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($netStream)
$stage = 'decode image'
Write-Verbose $stage
$decoder = Wait-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$stage = 'convert software bitmap'
Write-Verbose $stage
$bitmap = Wait-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$stage = 'recognize image text'
Write-Verbose $stage
$result = Wait-WinRT ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$lines = @(
    foreach ($line in $result.Lines) {
        $left = [double]::PositiveInfinity
        $top = [double]::PositiveInfinity
        $right = [double]::NegativeInfinity
        $bottom = [double]::NegativeInfinity
        foreach ($word in $line.Words) {
            $rect = $word.BoundingRect
            $x = [double]$rect.X
            $y = [double]$rect.Y
            $wordRight = $x + [double]$rect.Width
            $wordBottom = $y + [double]$rect.Height
            if ($x -lt $left) { $left = $x }
            if ($y -lt $top) { $top = $y }
            if ($wordRight -gt $right) { $right = $wordRight }
            if ($wordBottom -gt $bottom) { $bottom = $wordBottom }
        }
        [pscustomobject]@{
            text = $line.Text
            x = if ([double]::IsInfinity($left)) { 0.0 } else { $left }
            y = if ([double]::IsInfinity($top)) { 0.0 } else { $top }
            width = if ([double]::IsInfinity($right)) { 0.0 } else { $right - $left }
            height = if ([double]::IsInfinity($bottom)) { 0.0 } else { $bottom - $top }
        }
    }
)
$stream.Dispose()
$netStream.Dispose()
[pscustomobject]@{
    width = [double]$bitmap.PixelWidth
    height = [double]$bitmap.PixelHeight
    text = [string]$result.Text
    lines = $lines
} | ConvertTo-Json -Depth 6 -Compress
$bitmap.Dispose()
}

$utf8 = New-Object System.Text.UTF8Encoding $false
$reader = New-Object System.IO.StreamReader ([Console]::OpenStandardInput()), $utf8
$writer = New-Object System.IO.StreamWriter ([Console]::OpenStandardOutput()), $utf8
$writer.AutoFlush = $true
$writer.WriteLine('ready')
while ($null -ne ($imageData = $reader.ReadLine())) {
    try {
        $answer = Read-Image $imageData
    } catch {
        $answer = @{ error = [string]$_.Exception.Message } | ConvertTo-Json -Compress
    }
    $writer.WriteLine($answer)
}
