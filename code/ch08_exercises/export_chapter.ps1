# PowerShell 7. Refresh only the chapter block. The benchmark data is separate.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$page = Join-Path $root 'assets/labs/ch08/index.html'
$graph = Join-Path $root 'assets/graphs/ch08.svg'
$body = (ConvertFrom-Markdown -Path (Join-Path $root 'docs/ch08.md')).Html
$body = $body -replace '(?s)(<section class="interactive-lab" [^>]+>).*?</section>', '$1</section>'
if ([regex]::Matches($body, 'data-topic="[0-8]"').Count -ne 9) { throw 'Missing chapter labs' }

$src = 'data:image/svg+xml;base64,' + [Convert]::ToBase64String([IO.File]::ReadAllBytes($graph))
$body = $body.Replace('../assets/graphs/ch08.svg', $src)
$body = $body.Replace('href="./assets/graphs/ch08.svg" download', 'href="' + $src + '" download="ch08.svg"')
$repo = 'https://github.com/Moonlit25717/intelligent-analytical-chemistry/blob/ch08/issue-1/'
$body = $body.Replace('href="../code/', 'href="' + $repo + 'code/')
$body = $body.Replace('href="./code/', 'href="' + $repo + 'code/')
$body = $body.Replace('href="./downloads/', 'href="' + $repo + 'downloads/')
$body = $body.Replace('href="#/resources/', 'href="' + $repo + 'resources/')
$body = $body.Replace('README?id=ch08', 'README.md#ch08')
$body = $body.Replace('" download>', '">')
$body = $body -replace '(<h2 id=")[^"]+(">8\.([1-8]) )', '$1ch08-$3$2'
$html = [IO.File]::ReadAllText($page)
$start = '<!-- chapter-start -->'
$end = '<!-- chapter-end -->'
$left = $html.IndexOf($start)
$right = $html.IndexOf($end)
if ($left -lt 0 -or $right -le $left) { throw 'Chapter markers missing' }
$result = $html.Substring(0, $left + $start.Length) + [Environment]::NewLine + $body + $html.Substring($right)
[IO.File]::WriteAllText($page, $result.ReplaceLineEndings([Environment]::NewLine))
