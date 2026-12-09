[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$HostRepo,
    [Parameter(Mandatory)][string]$BundledModules,
    [Parameter(Mandatory)][string]$CandidatePython,
    [Parameter(Mandatory)][string]$Output
)

$ErrorActionPreference = 'Stop'
$pin = 'd44be70d23132953118f79ca77df8a6757896483'
$workbenchPath = 'apps/cli/integrations/hippocampus/workbench'
$hostRoot = (Resolve-Path -LiteralPath $HostRepo).Path
$modules = (Resolve-Path -LiteralPath $BundledModules).Path
$python = (Resolve-Path -LiteralPath $CandidatePython).Path
$outputRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if (Test-Path -LiteralPath $outputRoot) {
    throw 'Choose a new directory for the isolated W2 replay'
}
New-Item -ItemType Directory -Path $outputRoot | Out-Null
$archive = Join-Path $outputRoot 'w2-source.zip'
git -C $hostRoot archive --format=zip --output=$archive $pin $workbenchPath
if ($LASTEXITCODE) {
    throw 'Cannot read the frozen W2 source'
}
$copy = Join-Path $outputRoot 'w2-source'
Expand-Archive -LiteralPath $archive -DestinationPath $copy
New-Item -ItemType Junction -Path (Join-Path $copy 'node_modules') -Target $modules | Out-Null
$workbench = Join-Path $copy $workbenchPath
$bridge = Join-Path $workbench 'runtime_context.py'
& $python -I -B $bridge --identity > (Join-Path $outputRoot 'installed-identity.json')
if ($LASTEXITCODE) {
    throw 'Frozen bridge cannot import the candidate wheel'
}

$priorProject = $env:HPC_W2_FIXTURE_PROJECT
$priorTestPython = $env:HIPPO_TEST_PYTHON
$run = Join-Path $outputRoot 'run'
try {
    $env:HPC_W2_FIXTURE_PROJECT = Join-Path $run 'project'
    $env:HIPPO_TEST_PYTHON = $python
    $original = Join-Path $outputRoot 'runtime_context.original.py'
    Copy-Item -LiteralPath $bridge -Destination $original
    $anchor = '    if event["action"] in ("exchange.put", "exchange.read"):'
    $source = [IO.File]::ReadAllText($bridge)
    if (!$source.Contains($anchor)) {
        throw 'Frozen bridge shape differs from the pinned contract'
    }
    $extension = @"
    if event["action"] == "cognitive":
        import os
        from codex_memory.cognitive.cli import dispatch
        from codex_memory.cognitive.store import CognitiveStore

        root = Path(event["root"]).resolve(strict=True)
        fixture_root = Path(os.environ["HPC_W2_FIXTURE_PROJECT"]).resolve(strict=True)
        if root != fixture_root or event["scope"] != "isolated-node":
            raise ValueError("cognitive replay requires the isolated fixture")
        with CognitiveStore(root) as store:
            return dispatch(store, event["operation"], event["scope"], event["payload"])
"@
    [IO.File]::WriteAllText($bridge, $source.Replace($anchor, $extension + [char]10 + $anchor))
    git diff --no-index -- $original $bridge *> (Join-Path $outputRoot 'fixture-adapter.patch')
    if ($LASTEXITCODE -ne 1) {
        throw 'The isolated bridge patch could not be generated'
    }
    node --experimental-transform-types (Join-Path $PSScriptRoot 'verify_cognitive_w2.mjs') $workbench $python $run *> (Join-Path $outputRoot 'replay.log')
    if ($LASTEXITCODE) {
        Get-Content -LiteralPath (Join-Path $outputRoot 'replay.log') -Tail 32
        throw 'W2 replay failed'
    }
    node --experimental-transform-types --test (Join-Path $workbench 'learning.test.ts') (Join-Path $workbench 'window-policy.test.ts') *> (Join-Path $outputRoot 'host-tests.log')
    if ($LASTEXITCODE) {
        Get-Content -LiteralPath (Join-Path $outputRoot 'host-tests.log') -Tail 32
        throw 'Frozen W2 regression failed'
    }
    Get-Content -LiteralPath (Join-Path $outputRoot 'replay.log') -Tail 1
    Get-Content -LiteralPath (Join-Path $outputRoot 'host-tests.log') -Tail 9
} finally {
    $env:HPC_W2_FIXTURE_PROJECT = $priorProject
    $env:HIPPO_TEST_PYTHON = $priorTestPython
}
