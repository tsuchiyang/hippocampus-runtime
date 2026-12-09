import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash, randomUUID} from 'node:crypto'
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'

// The input folder contains the pinned W2 files extracted into an isolated copy.
const [workbench, python, directory] = process.argv.slice(2).map(path => resolve(path))
assert.ok(workbench && python && directory)
const load = name => import(pathToFileURL(join(workbench, name)))
const {runtimeContext} = await load('runtime-context.ts')
const {Store, composerAgentId} = await load('state.ts')
const {ExperienceLibrary} = await load('experience.ts')
const {MemoryExchange} = await load('memory-exchange.ts')
const {digest, now, stamp} = await load('continuity.ts')

const project = join(directory, 'project')
const home = join(directory, 'w2-home')
mkdirSync(project, {recursive:true})
mkdirSync(home, {recursive:true})
execFileSync('git', ['init', '-q', project])
const scope = 'isolated-node'
const owner = {space:scope, agent:'fixture-origin'}
const peer = {space:scope, agent:'fixture-peer'}
const other = {space:'different-project', agent:'fixture-peer'}
const sha = raw => createHash('sha256').update(raw).digest('hex')
const env = entry => ({entry, package_type:'node'})
const run = (operation, payload) => runtimeContext(python, {action:'cognitive',
  operation, root:project, scope, payload})
const goal = 'Review Node package entry / 核对包入口'
const shell = process.platform === 'win32' ? 'pwsh' : 'bash'
const command = 'node --test check.test.cjs'
const limits = {token_budget:16000, context_limit:20000, output_reserve:2000}

function setProject(entry) {
  writeFileSync(join(project, 'package.json'), JSON.stringify({main:entry}) + '\n')
  writeFileSync(join(project, entry), 'module.exports = {ready:true}\n')
  writeFileSync(join(project, 'check.test.cjs'),
    'require("node:assert/strict").equal(require("./").ready, true)\n')
}
setProject('entry.cjs')

const store = new Store(join(home, 'state.sqlite'), 70)
const learning = new ExperienceLibrary(store, home, python)
const exchange = new MemoryExchange(home, python)
try {
  const originalRule = '不得提交网络请求。仅查询未知操作的原 ID。'
  const prompt = await run('evidence', {text:originalRule, source_type:'user_instruction',
    source_ref:'w2-fixture:task-prompt', occurrence_id:'fixture-rule'})
  const rule = await run('constraint', {statement:originalRule, evidence:prompt.ref})
  const task = store.submit(composerAgentId, goal, [], randomUUID(), 40,
    [{from:'user', text:goal, time:now()}], {native:true, prompt:goal,
      modelId:'local:fixture', modelLabel:'fixture', project, parentId:null})
  learning.select(store.task(task.id), project, goal, {tools:['read', shell], native:[]})
  let discoveryReads = 0

  function recordJob(name, output, path) {
    const runtime = store.task(task.id).runtime
    const id = 'job-' + randomUUID()
    const snapshot = name === shell ? stamp(project, runtime.jobs.flatMap(job => job.path ? [job.path] : [])) : undefined
    const job = {id, window:'fixture', actor:'main', name, label:name, goal:runtime.goal,
      status:'succeeded', start:now(), end:now(), output, resultDigest:digest(output),
      ...(path ? {path} : {}), ...(snapshot ? {command, before:snapshot, after:snapshot} : {})}
    const evidence = join(home, 'tasks', task.id, 'evidence')
    mkdirSync(evidence, {recursive:true})
    writeFileSync(join(evidence, digest(id) + '.txt'), output)
    store.change(task.id, 'fixture.job', name, state => {
      state.jobs.push(job)
      if (snapshot) state.accepted = {job:id, stamp:snapshot}
    })
    return job
  }

  function discover() {
    discoveryReads++
    return readFileSync(join(project, 'package.json'), 'utf8')
  }
  const rawManifest = discover()
  const entry = JSON.parse(rawManifest).main
  const readJob = recordJob('read', rawManifest, 'package.json')
  recordJob('read', readFileSync(join(project, entry), 'utf8'), entry)
  const rawCheck = execFileSync(process.execPath, ['--test', '--test-reporter=tap', 'check.test.cjs'], {cwd:project, encoding:'utf8'})
  assert.match(rawCheck, /# pass 1\b/)
  const checkJob = recordJob(shell, rawCheck)
  store.recordProject(task.id, {from:'assistant', text:'Verified the current entry.', time:now()})
  const finished = store.update(task.id, {state:'completed'}, 'task.delivery', 'finished')

  async function onFinished(row) {
    learning.enqueue(row, 'completed')
    learning.enqueue(row, 'completed')
    await learning.ready(project)
    const found = store.task(row.id).runtime.learning.at(-1)
    assert.equal(found.status, 'complete', found.error)
    assert.equal(found.assessment.verification, row.id + '/' + checkJob.id)
    const skill = found.skill
    assert.ok(skill, 'W2 Learning should produce a method from the observed Node tool trace')
    const receipt = await run('evidence', {text:rawCheck, source_type:'tool_execution',
      source_ref:found.assessment.verification, occurrence_id:found.id, task_id:row.id,
      task_outcome:'completed', check_result:'pass',
      environment_fingerprint:sha(JSON.stringify(env(entry)))})
    const request = {enabled:true, task_id:row.id, closeout_id:found.id, outcome:'completed',
      environment:env(entry), evidence_refs:[receipt.ref], check_ref:receipt.ref,
      method:{series:skill.id, problem:skill.purpose, terms:['Node package entry', '包入口'],
        steps:skill.procedures, checks:skill.checks, parameters:['Use the current manifest main and current local tests'],
        limitations:skill.avoid, instance:{paths:skill.paths}, conditions:{package_type:'node'},
        environment_keys:['entry', 'package_type']}}
    const saved = await run('closeout', request)
    assert.deepEqual(await run('closeout', request), saved)
    return saved.method_ref
  }
  const method = await onFinished(finished)
  assert.ok(method.startsWith('claim-'))
  const observedManifest = await run('evidence', {text:rawManifest, source_type:'tool_execution',
    source_ref:readJob.id, occurrence_id:readJob.id, operation_id:readJob.id, outcome:'confirmed'})
  const unresolved = await run('evidence', {text:'Fixture transport did not report terminal state.',
    source_type:'tool_execution', source_ref:'w2-fixture:op-41', occurrence_id:'op-41-unknown',
    operation_id:'op-41', outcome:'unknown'})

  const active = randomUUID()
  const completed = {id:readJob.id, summary:'Manifest already read. Current entry is ' + entry,
    evidence_ref:observedManifest.ref}
  const unknown = {id:'op-41', summary:'Query the original host operation', evidence_ref:unresolved.ref}
  const spec = {task_id:active, goal, scope, environment:env(entry),
    acceptance_criteria:['Retain the prior read and verify the current entry'],
    state:{completed:[completed], pending:['Current entry verification'], hypotheses:['Could expose stale export'],
      unknown_operations:[unknown], next_steps:['Query op-41'], pinned:[method]}, ...limits}
  const checkpoint = await run('checkpoint', {spec, previous:null})
  const window = randomUUID()
  const resumeRequest = {task_id:active, environment:env(entry),
    audience:{agent_id:peer.agent, task_id:active, window_id:window, generation:2}, limits}
  const result = await run('resume', resumeRequest)
  assert.equal(result.status, 'READY')
  assert.equal(result.checkpoint_ref, checkpoint.ref)
  const context = JSON.parse(result.context)
  assert.equal(context.required_context[rule.ref].value.statement, originalRule)
  assert.deepEqual(context.current_state.completed, [completed])
  assert.deepEqual(context.current_state.unknown_operations, [unknown])
  assert.equal(context.required_context[method].value.assessment.use_status, 'allow_direct')
  assert.equal(context.required_context[method].value.visibility, 'unconfirmed')
  assert.equal((await run('resume', resumeRequest)).context, result.context)

  const prepared = await runtimeContext(python, {action:'handoff', window, pack:{task:active},
    text:result.context, generation:2, limit:32000})
  assert.equal(prepared.context, result.context)
  assert.equal(prepared.context_digest, sha(Buffer.from(result.context)))
  const checkedEntry = execFileSync(process.execPath, ['--test', '--test-reporter=tap', 'check.test.cjs'], {cwd:project, encoding:'utf8'})
  assert.match(checkedEntry, /# pass 1\b/)
  const resumedDiscoveryReads = discoveryReads

  const pinned = context.required_context[method].value.content
  const material = await run('read', {ref:method, sha256_expected:pinned.sha256})
  const raw = Buffer.from(material.base64, 'base64')
  const exact = raw.toString('utf8') + '\n交接📦'
  const boundary = raw.length + 1
  exchange.actor(owner)
  exchange.actor(peer)
  exchange.actor(other)
  const ref = await exchange.publish(owner, exact, method, [observedManifest.ref],
    {body:{start:0, end:raw.length}, marker:{start:boundary, end:Buffer.byteLength(exact)}})
  await assert.rejects(exchange.pull(peer, 'missing', ref, ['marker']))
  const grant = exchange.grant(owner, peer, ref, 'READ_SELECTED_FRAGMENTS', ['marker'], Date.now()+60000)
  exchange.checkHandoff(owner, peer, ref, grant.grant)
  await assert.rejects(exchange.pull(other, grant.grant, ref, ['marker']))
  await assert.rejects(exchange.pull(peer, grant.grant, ref, ['body']))
  const read = await exchange.pull(peer, grant.grant, ref, ['marker'])
  assert.equal(read.text, '交接📦')
  assert.equal(read.bytes, Buffer.byteLength('交接📦'))
  assert.equal(read.source, method)
  assert.equal(exchange.handoffRead(peer, ref, grant.grant), read.receipt)
  exchange.revoke(owner, grant.grant)
  await assert.rejects(exchange.pull(peer, grant.grant, ref, ['marker']))

  // The isolated control performs discovery again when no checkpoint is available.
  assert.equal(JSON.parse(discover()).main, entry)
  const coldDiscoveryReads = discoveryReads
  setProject('new-entry.cjs')
  const changed = await run('resume', {...resumeRequest, environment:env('new-entry.cjs')})
  assert.equal(JSON.parse(changed.context).required_context[method].value.assessment.use_status, 'revalidate_first')
  const recheck = execFileSync(process.execPath, ['--test', '--test-reporter=tap', 'check.test.cjs'], {cwd:project, encoding:'utf8'})
  const refForVerification = await run('evidence', {text:recheck, source_type:'tool_execution',
    source_ref:'w2-fixture:current-entry-check', occurrence_id:'fresh-check',
    verification_subject:method, check_result:'pass',
    environment_fingerprint:sha(JSON.stringify(env('new-entry.cjs')))})
  await run('verification', {claim:method, method:'node --test (isolated fixture)', result:'pass',
    evidence_refs:[refForVerification.ref], environment:env('new-entry.cjs')})
  const fresh = await run('resume', {...resumeRequest, environment:env('new-entry.cjs')})
  assert.equal(JSON.parse(fresh.context).required_context[method].value.assessment.use_status, 'allow_direct')

  process.stdout.write(JSON.stringify({status:'PASS', hostLearning:store.task(task.id).runtime.learning.length,
    frozenHandoff:true, hostExchange:{pinnedFragment:true, sha256:ref.sha,
      deniedWithoutGrant:true, deniedOutsideScope:true, deniedExcludedFragment:true, deniedAfterRevocation:true},
    context:{hardConstraint:true, checkpoint:checkpoint.ref, unknownOperation:unknown.id,
      stable:true, bytes:result.context_bytes, revalidatedChangedEnvironment:true},
    localChecks:3, discoveryReads:{resumed:resumedDiscoveryReads, coldControl:coldDiscoveryReads},
    paidModelCalls:0, providerBilling:null}) + '\n')
} finally {
  await learning.close()
  exchange.close()
  store.close()
}
