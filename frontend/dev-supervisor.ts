import { exec, spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { copyFileSync, existsSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import type { Connect, Plugin } from 'vite'

/**
 * Dev-server supervisor for the two processes the UI cannot start by itself.
 *
 * Vite already runs on the developer's machine, so it is the one place that can
 * spawn a stopped Credo backend or launch the Ollama daemon — and, because it
 * owns those children, restart them later. In production the built frontend is
 * served by the backend itself, which cannot restart itself, so these routes
 * simply report that they are unavailable there.
 */

const HERE = dirname(fileURLToPath(import.meta.url))
const REPO_ROOT = resolve(HERE, '..')

const API_HOST = '127.0.0.1'
const API_PORT = Number(process.env.CREDO_API_PORT || 8000)
const OLLAMA_URL = (process.env.CREDO_OLLAMA_URL || 'http://127.0.0.1:11434').replace(/\/$/, '')

const BACKEND_START_TIMEOUT_MS = 90_000
const OLLAMA_START_TIMEOUT_MS = 30_000
const MAX_LOG_LINES = 60

const logLines: string[] = []
const pushLog = (source: string, chunk: Buffer | string) => {
  for (const line of chunk.toString().split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed) continue
    logLines.push(`[${source}] ${trimmed}`)
  }
  if (logLines.length > MAX_LOG_LINES) logLines.splice(0, logLines.length - MAX_LOG_LINES)
}

let backendChild: ChildProcessWithoutNullStreams | null = null
let ollamaChild: ChildProcessWithoutNullStreams | null = null
let backendOperation: string | null = null
let ollamaOperation: string | null = null
let setupOperation: string | null = null

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

const probe = async (url: string, timeoutMs = 1500): Promise<number | null> => {
  try {
    const resp = await fetch(url, {
      cache: 'no-store',
      signal: AbortSignal.timeout(timeoutMs),
    })
    return resp.status
  } catch {
    return null
  }
}

const backendHealthUrl = `http://${API_HOST}:${API_PORT}/health`
const ollamaVersionUrl = `${OLLAMA_URL}/api/version`

const waitForBackend = async (timeoutMs: number) => {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if ((await probe(backendHealthUrl)) === 200) return true
    await sleep(1000)
  }
  return false
}

const waitForOllama = async (timeoutMs: number) => {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if ((await probe(ollamaVersionUrl)) === 200) return true
    await sleep(750)
  }
  return false
}

const venvPythonPath = () =>
  join(
    REPO_ROOT,
    '.venv',
    process.platform === 'win32' ? 'Scripts' : 'bin',
    process.platform === 'win32' ? 'python.exe' : 'python'
  )

/** Prefer the project virtualenv so a UI-started backend has the installed dependencies. */
const pythonCommand = () =>
  process.env.CREDO_PYTHON ||
  (existsSync(venvPythonPath())
    ? venvPythonPath()
    : process.platform === 'win32'
      ? 'python'
      : 'python3')

const runSetupCommand = (command: string, args: string[], cwd = REPO_ROOT) =>
  new Promise<number>((resolve) => {
    pushLog('setup', `$ ${command} ${args.join(' ')}`)
    const child = spawn(command, args, {
      cwd,
      env: { ...process.env, PYTHONUNBUFFERED: '1', PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
      shell: process.platform === 'win32',
    })
    child.stdout.on('data', (chunk) => pushLog('setup', chunk))
    child.stderr.on('data', (chunk) => pushLog('setup', chunk))
    child.on('error', (err) => {
      pushLog('setup', `failed to launch: ${err.message}`)
      resolve(1)
    })
    child.on('exit', (code) => resolve(code ?? 1))
  })

/** Creates the venv, installs dependencies and starts the backend from the dev server. */
const runSetup = async (): Promise<{ ok: boolean; message: string }> => {
  const venv = venvPythonPath()

  if (!existsSync(venv)) {
    const systemPython =
      process.env.CREDO_PYTHON || (process.platform === 'win32' ? 'python' : 'python3')
    if ((await runSetupCommand(systemPython, ['-m', 'venv', '.venv'])) !== 0) {
      return { ok: false, message: 'Could not create the Python virtual environment.' }
    }
  }

  const marker = join(REPO_ROOT, '.venv', '.credo-deps-v4')
  if (!existsSync(marker)) {
    if ((await runSetupCommand(venv, ['-m', 'pip', 'install', '--upgrade', 'pip'])) !== 0) {
      return { ok: false, message: 'Could not upgrade pip in the virtual environment.' }
    }
    if ((await runSetupCommand(venv, ['-m', 'pip', 'install', '-r', 'requirements.txt'])) !== 0) {
      return { ok: false, message: 'Python dependency installation failed.' }
    }
    if ((await runSetupCommand(venv, ['-m', 'pip', 'install', '-e', '.'])) !== 0) {
      return { ok: false, message: 'Could not install Credo into the virtual environment.' }
    }
    writeFileSync(marker, new Date().toISOString(), 'utf8')
  }

  const envFile = join(REPO_ROOT, '.env')
  if (!existsSync(envFile) && existsSync(join(REPO_ROOT, '.env.example'))) {
    copyFileSync(join(REPO_ROOT, '.env.example'), envFile)
  }

  if (!existsSync(join(REPO_ROOT, 'frontend', 'node_modules'))) {
    if ((await runSetupCommand('npm', ['install'], join(REPO_ROOT, 'frontend'))) !== 0) {
      return { ok: false, message: 'Frontend dependency installation failed.' }
    }
  }

  if ((await probe(backendHealthUrl)) !== 200) {
    spawnBackend()
    if (!(await waitForBackend(BACKEND_START_TIMEOUT_MS))) {
      return {
        ok: false,
        message: 'The backend did not answer /health after setup. Check the log below.',
      }
    }
  }

  return { ok: true, message: 'Credo is set up and the backend is running.' }
}

const spawnBackend = () => {
  const child = spawn(
    pythonCommand(),
    ['-m', 'uvicorn', 'credo.api.app:app', '--host', API_HOST, '--port', String(API_PORT)],
    { cwd: REPO_ROOT, env: { ...process.env, PYTHONUNBUFFERED: '1', PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' } }
  )
  child.stdout.on('data', (chunk) => pushLog('backend', chunk))
  child.stderr.on('data', (chunk) => pushLog('backend', chunk))
  child.on('exit', (code) => {
    pushLog('backend', `process exited with code ${code ?? 'null'}`)
    if (backendChild === child) backendChild = null
  })
  child.on('error', (err) => pushLog('backend', `failed to launch: ${err.message}`))
  backendChild = child
  return child
}

const resolveOllamaBinary = (): string | null => {
  const override = process.env.OLLAMA_BIN
  if (override && existsSync(override)) return override

  const candidates = [
    process.platform === 'win32'
      ? join(process.env.LOCALAPPDATA || join(homedir(), 'AppData', 'Local'), 'Programs', 'Ollama', 'ollama.exe')
      : '',
    process.platform === 'win32' ? join(process.env.PROGRAMFILES || 'C:\\Program Files', 'Ollama', 'ollama.exe') : '',
    '/Applications/Ollama.app/Contents/Resources/ollama',
    '/usr/local/bin/ollama',
    '/usr/bin/ollama',
    '/opt/homebrew/bin/ollama',
  ].filter(Boolean)

  for (const candidate of candidates) {
    if (existsSync(candidate)) return candidate
  }
  // Fall back to PATH lookup by the spawn call itself.
  return 'ollama'
}

const spawnOllama = () => {
  const binary = resolveOllamaBinary()
  if (!binary) return null
  const child = spawn(binary, ['serve'], {
    cwd: homedir(),
    detached: process.platform !== 'win32',
    env: process.env,
  })
  child.stdout.on('data', (chunk) => pushLog('ollama', chunk))
  child.stderr.on('data', (chunk) => pushLog('ollama', chunk))
  child.on('exit', (code) => {
    pushLog('ollama', `process exited with code ${code ?? 'null'}`)
    if (ollamaChild === child) ollamaChild = null
  })
  child.on('error', (err) => pushLog('ollama', `failed to launch: ${err.message}`))
  ollamaChild = child
  return child
}

const stopBackend = async () => {
  const child = backendChild
  if (!child) return
  pushLog('backend', 'stopping managed backend process')
  child.kill()
  const deadline = Date.now() + 10_000
  while (Date.now() < deadline) {
    if ((await probe(backendHealthUrl)) === null) break
    await sleep(500)
  }
  backendChild = null
}

const stopOllama = async () => {
  pushLog('ollama', 'stopping Ollama process...')
  if (ollamaChild) {
    try {
      ollamaChild.kill()
    } catch {}
  }
  if (process.platform === 'win32') {
    try {
      await new Promise<void>((resolve) => {
        exec('taskkill /F /IM ollama.exe /T', () => resolve())
      })
    } catch {}
  } else {
    try {
      await new Promise<void>((resolve) => {
        exec('pkill -f "ollama serve" || pkill ollama', () => resolve())
      })
    } catch {}
  }

  const deadline = Date.now() + 8_000
  while (Date.now() < deadline) {
    if ((await probe(ollamaVersionUrl)) === null) break
    await sleep(400)
  }
  ollamaChild = null
}

const status = async () => {
  const [backendStatus, ollamaStatus] = await Promise.all([
    probe(backendHealthUrl),
    probe(ollamaVersionUrl),
  ])
  return {
    backend: {
      reachable: backendStatus === 200,
      port: API_PORT,
      managed: Boolean(backendChild),
      pid: backendChild?.pid ?? null,
      command: `${pythonCommand()} -m uvicorn credo.api.app:app --port ${API_PORT}`,
      operation: backendOperation,
    },
    ollama: {
      running: ollamaStatus !== null && ollamaStatus === 200,
      base_url: OLLAMA_URL,
      managed: Boolean(ollamaChild),
      pid: ollamaChild?.pid ?? null,
      operation: ollamaOperation,
    },
    setup_operation: setupOperation,
    log: logLines.slice(-25).join('\n'),
  }
}

const sendJson = (res: Parameters<Connect.NextHandleFunction>[1], code: number, body: unknown) => {
  res.statusCode = code
  res.setHeader('Content-Type', 'application/json')
  res.setHeader('Cache-Control', 'no-store')
  res.end(JSON.stringify(body))
}

export function credoSupervisor(): Plugin {
  return {
    name: 'credo-supervisor',
    apply: 'serve',
    configureServer(server) {
      const handler: Connect.NextHandleFunction = async (req, res, next) => {
        const url = (req.url || '').split('?')[0]
        if (!url.startsWith('/__credo/system')) return next()

        if (req.method === 'GET' && url === '/__credo/system/status') {
          return sendJson(res, 200, await status())
        }

        if (req.method === 'POST' && url === '/__credo/system/backend/restart') {
          if (backendOperation) {
            return sendJson(res, 409, { detail: 'A backend operation is already running.' })
          }
          backendOperation = 'restarting'
          try {
            await stopBackend()
            spawnBackend()
            const ready = await waitForBackend(BACKEND_START_TIMEOUT_MS)
            return sendJson(res, ready ? 200 : 500, {
              ...(await status()),
              ok: ready,
              message: ready
                ? 'Credo backend restarted.'
                : 'The backend did not answer /health after the restart. Check the log below.',
            })
          } finally {
            backendOperation = null
          }
        }

        if (req.method === 'POST' && url === '/__credo/system/backend/start') {
          if (backendOperation) {
            return sendJson(res, 409, { detail: 'A backend operation is already running.' })
          }
          if ((await probe(backendHealthUrl)) === 200) {
            return sendJson(res, 200, {
              ...(await status()),
              ok: true,
              message: 'The backend is already running.',
            })
          }
          backendOperation = 'starting'
          try {
            spawnBackend()
            const ready = await waitForBackend(BACKEND_START_TIMEOUT_MS)
            return sendJson(res, ready ? 200 : 500, {
              ...(await status()),
              ok: ready,
              message: ready
                ? 'Credo backend started.'
                : 'The backend did not answer /health in time. Check the log below.',
            })
          } finally {
            backendOperation = null
          }
        }

        if (req.method === 'POST' && url === '/__credo/system/setup') {
          if (setupOperation || backendOperation) {
            return sendJson(res, 409, { detail: 'A setup or backend operation is already running.' });
          }
          setupOperation = 'installing';
          try {
            const result = await runSetup();
            return sendJson(res, result.ok ? 200 : 500, {
              ...(await status()),
              ...result,
            });
          } finally {
            setupOperation = null;
          }
        }

        if (req.method === 'POST' && url === '/__credo/system/ollama/restart') {
          if (ollamaOperation) {
            return sendJson(res, 409, { detail: 'An Ollama operation is already running.' })
          }
          ollamaOperation = 'restarting'
          try {
            await stopOllama()
            spawnOllama()
            const ready = await waitForOllama(OLLAMA_START_TIMEOUT_MS)
            return sendJson(res, ready ? 200 : 500, {
              ok: ready,
              message: ready
                ? 'Ollama restarted successfully.'
                : `Ollama did not answer ${OLLAMA_URL} after restart. Check the log below.`,
              ...(await status()),
            })
          } finally {
            ollamaOperation = null
          }
        }

        if (req.method === 'POST' && url === '/__credo/system/ollama/start') {
          if (ollamaOperation) {
            return sendJson(res, 409, { detail: 'An Ollama operation is already running.' })
          }
          if ((await probe(ollamaVersionUrl)) === 200) {
            return sendJson(res, 200, {
              ok: true,
              message: 'Ollama is already running.',
              ...(await status()),
            })
          }
          ollamaOperation = 'starting'
          try {
            spawnOllama()
            const ready = await waitForOllama(OLLAMA_START_TIMEOUT_MS)
            return sendJson(res, ready ? 200 : 500, {
              ok: ready,
              message: ready
                ? 'Ollama started.'
                : `Ollama did not answer ${OLLAMA_URL} in time. Check the log below.`,
              ...(await status()),
            })
          } finally {
            ollamaOperation = null
          }
        }

        if (req.method === 'POST' && url === '/__credo/system/tools/ffmpeg/install') {
          pushLog('tools', 'Running portable FFmpeg installer (scripts/install_ffmpeg.py)...')
          const installer = join(REPO_ROOT, 'scripts', 'install_ffmpeg.py')
          const exitCode = await runSetupCommand(pythonCommand(), [installer])
          const success = exitCode === 0
          return sendJson(res, success ? 200 : 500, {
            ok: success,
            message: success
              ? 'Portable FFmpeg downloaded and installed into .tools/ffmpeg.'
              : 'FFmpeg installer encountered an error. Check the supervisor log.',
            ...(await status()),
          })
        }

        if (req.method === 'POST' && url === '/__credo/system/weights/download') {
          pushLog('weights', 'Running neural weights provisioner (scripts/download_weights.py)...')
          const downloader = join(REPO_ROOT, 'scripts', 'download_weights.py')
          const exitCode = await runSetupCommand(pythonCommand(), [downloader, '--download'])
          const success = exitCode === 0
          return sendJson(res, success ? 200 : 500, {
            ok: success,
            message: success
              ? 'Neural forensics weights downloaded and SHA-256 verified.'
              : 'Neural weights download encountered an error. Check the supervisor log.',
            ...(await status()),
          })
        }

        return sendJson(res, 404, { detail: `Unknown supervisor route: ${url}` })
      }

      server.middlewares.use(handler)

      // Only the backend we spawned is torn down with the dev server; Ollama is a
      // shared daemon other tools may be using, so it keeps running.
      server.httpServer?.once('close', () => {
        backendChild?.kill()
      })
    },
  }
}
