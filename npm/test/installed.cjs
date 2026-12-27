'use strict';

// Exercise an exact tarball in a new, offline consumer project.
// Run via npm so the child install uses the same npm CLI as the test suite.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { execFileSync } = require('node:child_process');
const { createRequire } = require('node:module');
const { tmpdir } = require('node:os');
const path = require('node:path');
const { createHash } = require('node:crypto');

const source = path.resolve(__dirname, '..');
const scratch = fs.mkdtempSync(path.join(tmpdir(), 'chronofy-install-'));
const client = path.join(scratch, 'client');
const node = process.execPath;
const npm = process.env.npm_execpath;
if (!npm) throw new Error('Run with npm run test:package');
const run = (...args) => execFileSync(node, args, { cwd: client, stdio: 'inherit' });

function install() {
  const supplied = process.argv[2];
  const tarball = supplied ? path.resolve(supplied) : path.join(scratch, JSON.parse(
    execFileSync(node, [npm, 'pack', '--ignore-scripts', '--json', '--pack-destination', scratch],
      { cwd: source, encoding: 'utf8' }),
  )[0].filename);
  const sha = createHash('sha256').update(fs.readFileSync(tarball)).digest('hex');
  console.log('Checking', path.basename(tarball), sha, process.version);
  fs.mkdirSync(client);
  fs.writeFileSync(path.join(client, 'package.json'), '{"name":"chronofy-consumer","private":true}');
  run(npm, 'install', '--offline', '--ignore-scripts', '--no-fund', '--no-audit', tarball);
  const local = createRequire(path.join(client, 'index.js'));
  const root = path.dirname(local.resolve('chronofy'));
  assert.equal(root, path.join(client, 'node_modules', 'chronofy'));
  assert.equal(fs.existsSync(path.join(root, 'node_modules')), false);
  const manifest = local('chronofy/package.json');
  assert.equal(manifest.version, require('../package.json').version);
  assert.deepEqual(manifest.dependencies ?? {}, {});
  assert.equal(manifest.license, 'MIT');
  assert.equal(manifest.exports, undefined);
  const api = local('chronofy');
  let checked = 0;
  for (const file of [
    'models', 'decay', 'retrieval/filter', 'verification/stl', 'analysis/corpusStats',
    'analysis/betaEstimator', 'scoring/temporalScorer', 'comparison/decayComparison', 'plugins',
  ]) {
    for (const [name, value] of Object.entries(local('chronofy/src/' + file))) {
      assert.equal(api[name], value, name);
      ++checked;
    }
  }
  assert.equal(api.DecayFunction, local('chronofy/src/decay/base').DecayFunction);
  assert.ok(new api.TTLDecay({ default_ttl: null }) instanceof api.DecayFunction);
  console.log('Legacy named exports match original module identities:', checked);
  return root;
}

function examples(root) {
  for (const file of ['README.md', 'API.md']) {
    const body = fs.readFileSync(path.join(root, file), 'utf8');
    const snippets = [...body.matchAll(/^```js\r?\n([\s\S]*?)^```/gm)];
    assert.ok(snippets.length, 'No JavaScript examples in ' + file);
    for (const snippet of snippets) run('-e', snippet[1]);
    console.log('Executed examples in', file, snippets.length);
  }
  const ts = fs.readFileSync(path.join(__dirname, 'consumer.ts'), 'utf8');
  fs.writeFileSync(path.join(client, 'consumer.ts'), ts.replaceAll('from ".."', 'from "chronofy"'));
  const examples = fs.readdirSync(path.join(root, 'examples')).filter(f => f.endsWith('.ts'));
  assert.deepEqual(examples.sort(), ['forecast.ts', 'schedule.ts']);
  for (const f of examples) fs.copyFileSync(path.join(root, 'examples', f), path.join(client, f));
  run(require.resolve('typescript/bin/tsc'), '--strict', '--target', 'ES2022',
    '--module', 'Node16', '--outDir', 'build', 'consumer.ts', ...examples);
  for (const f of examples) run('build/' + f.replace(/\.ts$/, '.js'));
}

function behavior() {
  // The original relative test imports resolve through this consumer's entry point.
  fs.writeFileSync(path.join(client, 'index.js'), "module.exports = require('chronofy');\n");
  const tests = path.join(client, 'tests');
  fs.mkdirSync(tests);
  for (const file of ['chronofy.test.js', 'decayValidation.test.js']) {
    fs.copyFileSync(path.join(source, 'tests', file), path.join(tests, file));
  }
  const config = {rootDir: client, testMatch: ['**/*.test.js'], testEnvironment: 'node'};
  run(require.resolve('jest/bin/jest'), '--runInBand', '--ci', '--config', JSON.stringify(config));
  const modern = fs.readdirSync(__dirname).filter(f => f.endsWith('.test.cjs'));
  for (const f of ['vectors.json', ...modern]) {
    fs.copyFileSync(path.join(__dirname, f), path.join(tests, f));
  }
  run('--test', ...modern.map(f => path.join(tests, f)));
}

try {
  const installed = install();
  examples(installed);
  behavior();
} finally {
  fs.rmSync(scratch, {recursive: true, force: true});
}
