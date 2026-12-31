/**
 * ZONOS3-Mini — desktop half.
 *
 * One status-bar chip reporting whether the ZONOS3 engine is resident, plus a
 * menu that sets how long it stays loaded after the last utterance.
 *
 * Data: GET /api/plugins/zonos3-tts/status — the JSON file the agent half writes
 * on every lease/residency change. The chip renders in the dashboard process;
 * the engine and its leases live in the agent process, so that file is the
 * handoff. POST /api/plugins/zonos3-tts/settings persists a new window, and the
 * agent re-reads it live (`_live_setting_fn`), so no restart is needed.
 *
 * Plain ESM, loaded uncompiled — UI is jsx() calls, not JSX syntax.
 *
 * SDK contract, verified against apps/desktop/src/sdk/index.ts:
 *   - `jsx` is NOT an SDK export; it comes from 'react/jsx-runtime'.
 *   - Only five DropdownMenu parts ship (Menu/Content/Item/Separator/Trigger).
 *     There is no `DropdownMenuLabel` — a styled div is the section label.
 *   - `useAtomValue` does not exist; the atom subscription is `useValue`.
 *     `useQuery` is the sanctioned polling layer.
 *   - `ctx.rest(path, opts)` is the only door to this plugin's backend
 *     namespace. `PluginRestOptions` is `{ method, body, upload, timeoutMs }`.
 */

import {
  cn,
  Codicon,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  useQuery
} from '@hermes/plugin-sdk'
import { useEffect, useRef, useState } from 'react'
import { jsx } from 'react/jsx-runtime'

const ID = 'zonos3-tts'
const POLL_MS = 4000
const MENU_LABEL =
  'px-2 py-1 text-[0.6875rem] font-semibold uppercase tracking-wide text-muted-foreground'
const NOTE = 'px-2 pb-1 text-xs text-muted-foreground'

const WINDOWS = [
  { minutes: 5, seconds: 300 },
  { minutes: 10, seconds: 600 },
  { minutes: 15, seconds: 900 }
]

/** Render the engine state as a short chip label. */
function label(state) {
  if (!state || !state.ok) {
    // A stale or dead agent half used to be indistinguishable from a healthy
    // idle engine. Name the difference instead of implying "unloaded".
    return state && state.reason ? 'ZONOS3 offline' : 'ZONOS3'
  }
  const tts = state.tts
  if (tts === 'loading' || tts === 'starting') return 'ZONOS3 warming…'
  if (tts === 'unloading') return 'ZONOS3 stopping…'
  if (tts === 'warm') return 'ZONOS3 warm'
  if (tts === 'unloaded') return 'ZONOS3 unloaded'
  return `ZONOS3 ${tts || 'unknown'}`
}

/** "5 min" / "90 s" — a window, phrased for a menu row. */
function windowText(seconds) {
  const s = Number(seconds)
  if (!Number.isFinite(s) || s <= 0) return 'never'
  if (s % 60 === 0) return `${s / 60} min`
  return `${Math.round(s)} s`
}

/**
 * Voice selector: engine voices plus any clips dropped into the gallery folder.
 *
 * Deliberately NOT a catalogue browser. An in-menu catalogue with live previews
 * was tried and removed: every preview paid either a cold engine start (~80 s) or
 * a reference-encoder reload (~90 s after the 60 s decay), so a click took 1-2
 * minutes. Browsing belongs in a browser, so the catalogue is a link and this
 * menu only selects what is already available.
 */
function VoicePicker({ ctx, status }) {
  const [note, setNote] = useState("")

  const voices = useQuery({
    queryKey: [ID, "voices"],
    queryFn: () => ctx.rest("/voices"),
    refetchInterval: 15000
  })

  const data = voices.data || {}
  const engine = data.engine || []
  const local = data.local || []
  const current = data.current || (status && status.voice) || ""

  // One flat option list: engine voices keyed by their engine id, local clips by
  // name. A Select needs a single string value, so the two are prefixed.
  const options = [
    ...engine.map((v) => ({ value: v.id, label: v.label || v.id, group: "Engine" })),
    ...local.map((v) => ({ value: v.name, label: v.name, group: "Local clip" }))
  ]

  // The stored voice may be a NAME ("Savannah") or an engine id
  // ("default_de4d..."), so resolve the current label for display.
  const currentOption =
    options.find((o) => o.value === current) ||
    (current
      ? options.find((o) => (o.label || "").toLowerCase().startsWith(String(current).toLowerCase()))
      : undefined)

  const [pending, setPending] = useState("")

  const choose = (value) => {
    if (!value || value === current) return
    setPending(value)
    setNote("")
    ctx
      .rest("/settings", { method: "POST", body: { voice: value } })
      .then(() => {
        const picked = options.find((o) => o.value === value)
        setNote(`Voice set to ${picked ? picked.label : value} — applies to the next sentence`)
        voices.refetch()
      })
      .catch((err) => setNote(String((err && err.message) || err || "could not set voice")))
      .finally(() => setPending(""))
  }

  const openCatalogue = () => {
    try {
      window.hermesDesktop?.openExternal?.(
        data.catalogue_url || "https://ttslibrary.com/voices?language=English&gender=Female")
    } catch {
      /* no bridge in a plain browser */
    }
  }

  // Open the shipped voice samples folder in the OS file manager. `samples_dir`
  // comes from /voices (models/zonos3-mini/voices, where the existing clips
  // live); gallery_dir is only the fallback for a backend that predates
  // samples_dir. The desktop bridge's openDir opens it (and creates it if gone).
  const samplesFolder = () => data.samples_dir || data.gallery_dir || ""

  const openSamples = () => {
    const folder = samplesFolder()
    setNote("")
    const bridge = window.hermesDesktop
    if (bridge && typeof bridge.openDir === "function") {
      bridge
        .openDir(folder)
        .then((res) => {
          if (res && res.ok === false) {
            setNote(res.error || "Could not open the samples folder")
          } else {
            setNote("Opened the samples folder")
          }
        })
        .catch((err) =>
          setNote(String((err && err.message) || err || "Could not open the samples folder")))
      return
    }
    setNote(folder ? `Samples folder: ${folder}` : "Samples folder path unavailable")
  }

  if (voices.error) {
    return jsx("div", {
      className: NOTE,
      children: `Voice list unavailable: ${String((voices.error && voices.error.message) || voices.error)}`
    })
  }

  const engineOpts = options.filter((o) => o.group === "Engine")
  const localOpts = options.filter((o) => o.group === "Local clip")

  return jsx("div", {
    className: "space-y-1.5 px-1",
    children: [
      jsx(Select, {
        value: pending || currentOption?.value || current || "",
        onValueChange: choose,
        children: [
          jsx(SelectTrigger, {
            className: "h-7 text-xs",
            children: jsx(SelectValue, {
              placeholder: engine.length || local.length ? "Choose a voice…" : "Engine unloaded"
            })
          }),
          jsx(SelectContent, {
            className: "max-h-72",
            children: [
              engineOpts.length
                ? jsx("div", {
                  key: "grp-engine",
                  className: MENU_LABEL,
                  children: "Engine voices"
                })
                : null,
              ...engineOpts.map((o) =>
                jsx(SelectItem, { key: o.value, value: o.value, children: o.label })),
              localOpts.length
                ? jsx("div", {
                  key: "grp-local",
                  className: MENU_LABEL,
                  children: "Local clips"
                })
                : null,
              ...localOpts.map((o) =>
                jsx(SelectItem, { key: o.value, value: o.value, children: o.label }))
            ]
          })
        ]
      }),
      jsx(DropdownMenuItem, {
        onSelect: (e) => {
          if (e && e.preventDefault) e.preventDefault()
          openCatalogue()
        },
        children: [
          jsx(Codicon, { name: "link-external", className: "mr-2 text-xs" }),
          data.catalogue_label || "Browse voices (TTS Library)"
        ]
      }),
      jsx(DropdownMenuItem, {
        title: samplesFolder() || undefined,
        onSelect: (e) => {
          if (e && e.preventDefault) e.preventDefault()
          openSamples()
        },
        children: [
          jsx(Codicon, { name: "folder-opened", className: "mr-2 text-xs" }),
          "Open samples folder"
        ]
      }),
      note
        ? jsx("div", { className: NOTE, children: note })
        : jsx("div", {
          className: NOTE,
          children: currentOption
            ? `Now: ${currentOption.label}`
            : (current ? `Now: ${current}` : "No voice selected")
        })
    ]
  })
}

/** Unsloth-style toggle row: icon, bold label, On/Off capsule readout.
 * `on` is whether this row is the current selection. */
function ToggleRow({ icon, label, on, onSelect, title }) {
  return jsx(DropdownMenuItem, {
    title: title || label,
    onSelect,
    children: [
      jsx(Codicon, { name: icon, className: 'mr-2 text-xs' }),
      jsx('span', { className: 'font-medium', children: label }),
      jsx('span', {
        style: {
          marginLeft: 8, padding: '0 6px', borderRadius: 999, fontSize: 11,
          fontWeight: 600, color: on ? '#7ee787' : undefined,
          background: on ? 'rgba(46,160,67,0.12)' : 'rgba(127,127,127,0.10)',
          border: on ? '1px solid rgba(46,160,67,0.42)' : '1px solid rgba(127,127,127,0.25)'
        },
        children: on ? 'On' : 'Off'
      })
    ]
  })
}

function ZonosChip({ ctx }) {
  const status = useQuery({
    queryKey: [ID, 'status'],
    queryFn: () => ctx.rest('/status'),
    refetchInterval: POLL_MS
  })
  const [busyUnload, setBusy] = useState(false)
  const [unloadError, setError] = useState('')
  const [busyStt, setBusyStt] = useState(false)
  const [sttError, setSttError] = useState('')
  const [checking, setChecking] = useState(false)

  // Versions are slow-moving, so poll rarely. `fetch=0` keeps the poll off the
  // network; the "Check now" row asks for fetch=1 explicitly.
  const versions = useQuery({
    queryKey: [ID, 'versions'],
    queryFn: () => ctx.rest('/versions'),
    refetchInterval: 300000
  })

  // Clear a stale refusal as soon as the engine state changes.
  useEffect(() => {
    setError('')
  }, [status.data && status.data.tts])

  const state = status.data || { ok: false }
  const offline = !state.ok && Boolean(state.reason)
  const warm = state.ok && state.tts === 'warm'
  const busy = state.ok && (state.tts === 'loading' || state.tts === 'starting'
    || state.tts === 'unloading')
  const current = state.ok ? state.unload_after : undefined

  // Local web UIs, read from the live state so the links track the configured
  // engine instead of a hardcoded port: the ZONOS3 server serves the Voice
  // Studio at its endpoint, and the audio.cpp server serves the SenseVoice
  // WebUI at its endpoint (present only with the audio.cpp STT backend).
  const zonosUrl = state.ok ? (state.endpoint || '') : ''
  const sttInfo = (state.ok && state.stt) || {}
  const sttUrl = sttInfo.audiocpp_endpoint || ''
  const webUiNote = !state.ok
    ? 'Waiting for the agent half.'
    : sttUrl
      ? `Studio ${zonosUrl} · SenseVoice ${sttUrl}`
      : zonosUrl
        ? `Studio ${zonosUrl} — the SenseVoice WebUI needs the audio.cpp STT backend.`
        : 'No web UI endpoint is configured.'

  const openUrl = (url) => {
    if (!url) return
    const bridge = window.hermesDesktop
    if (bridge && typeof bridge.openExternal === 'function') {
      try { bridge.openExternal(url); return } catch { /* fall through */ }
    }
    try { window.open(url, '_blank', 'noopener') } catch { /* ignore */ }
  }

  const save = (patch) => {
    ctx
      .rest('/settings', { method: 'POST', body: patch })
      .then(() => status.refetch())
      .catch(() => {})
  }

  const unload = () => {
    setBusy(true)
    ctx
      .rest('/unload', { method: 'POST' })
      .then(() => {
        // The engine stops on the agent's next poll (~1 s), so poll a little
        // faster for a moment rather than refetching once and showing "warm".
        let tries = 0
        const tick = () => {
          status.refetch().finally(() => {
            tries += 1
            if (tries < 8) window.setTimeout(tick, 700)
            else setBusy(false)
          })
        }
        window.setTimeout(tick, 400)
      })
      .catch((err) => {
        setBusy(false)
        setError(String((err && err.message) || err || 'unload failed'))
      })
  }

  const unloadStt = () => {
    setBusyStt(true)
    ctx
      .rest('/stt/unload', { method: 'POST' })
      .then(() => {
        let tries = 0
        const tick = () => {
          status.refetch().finally(() => {
            tries += 1
            if (tries < 8) window.setTimeout(tick, 700)
            else setBusyStt(false)
          })
        }
        window.setTimeout(tick, 400)
      })
      .catch((err) => {
        setBusyStt(false)
        setSttError(String((err && err.message) || err || 'unload failed'))
      })
  }

  return jsx(DropdownMenu, {
    children: [
      jsx(DropdownMenuTrigger, {
        asChild: true,
        children: jsx('button', {
          type: 'button',
          className: cn(
            'hermes-zonos-chip inline-flex h-full items-center gap-1 px-1.5 text-[0.6875rem]',
            'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground',
            warm && 'hermes-zonos-chip-hot',
            busy && 'hermes-zonos-chip-busy',
            offline && 'hermes-zonos-chip-offline'
          ),
          title: offline ? `ZONOS3 agent half: ${state.reason}` : undefined,
          children: [
            jsx(Codicon, {
              name: busy ? 'sync' : warm ? 'unmute' : 'mute',
              spinning: Boolean(busy),
              className: 'hermes-zonos-chip-icon'
            }),
            jsx('span', { className: 'hermes-zonos-chip-label', children: label(state) })
          ]
        })
      }),
      jsx(DropdownMenuContent, {
        align: 'end',
        className: 'w-64',
        children: [
          // Failures are the only status text the menu carries; state details
          // stay in GET /api/plugins/zonos3-tts/status for logs and probes.
          offline
            ? jsx('div', { className: NOTE, children: `No agent reporting: ${state.reason}` })
            : null,
          offline ? jsx(DropdownMenuSeparator, {}) : null,
          jsx('div', { className: MENU_LABEL, children: 'Voice' }),
          jsx(VoicePicker, { ctx, status: state }),
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'Web UIs' }),
          jsx(DropdownMenuItem, {
            disabled: !zonosUrl,
            title: zonosUrl || undefined,
            onSelect: (e) => {
              if (e && e.preventDefault) e.preventDefault()
              openUrl(zonosUrl)
            },
            children: [
              jsx(Codicon, { name: 'link-external', className: 'mr-2 text-xs' }),
              'Open Zonos Voice Studio'
            ]
          }),
          jsx(DropdownMenuItem, {
            disabled: !sttUrl,
            title: sttUrl || undefined,
            onSelect: (e) => {
              if (e && e.preventDefault) e.preventDefault()
              openUrl(sttUrl)
            },
            children: [
              jsx(Codicon, { name: 'link-external', className: 'mr-2 text-xs' }),
              'Open SenseVoice Web UI'
            ]
          }),
          jsx('div', { className: NOTE, children: webUiNote }),
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'Versions' }),
          ...((versions.data && versions.data.items) || []).map((it) =>
            jsx('div', {
              key: it.name,
              className: 'flex items-baseline gap-1.5 px-2 text-[0.6875rem]',
              title: it.note || undefined,
              children: [
                jsx('span', { className: 'w-16 shrink-0 text-muted-foreground', children: it.name }),
                jsx('span', { className: 'truncate font-mono', children: String(it.version) }),
                it.state === 'behind'
                  ? jsx(Codicon, {
                    name: 'arrow-up',
                    className: 'ml-auto shrink-0 text-[10px] text-(--ui-warning, #d19a66)'
                  })
                  : null
              ]
            })
          ),
          (versions.data && versions.data.items || []).some((i) => i.state === 'behind')
            ? jsx('div', {
              className: NOTE,
              children: (() => {
                const e = (versions.data.items || []).find((i) => i.state === 'behind')
                return `Engine is ${e.behind} commit(s) behind and needs a REBUILD. `
                  + `Run: bash ~/.hermes/${e.update_script} (Windows: ~/AppData/Local/hermes)`
              })()
            })
            : jsx('div', {
              className: NOTE,
              children: 'SenseVoice has no upstream ONNX to pull; its export is frozen.'
            }),
          jsx(DropdownMenuItem, {
            disabled: Boolean(checking),
            onSelect: (e) => {
              if (e && e.preventDefault) e.preventDefault()
              setChecking(true)
              ctx
                .rest('/versions?fetch=1', { timeoutMs: 60000 })
                .then(() => versions.refetch())
                .catch(() => {})
                .finally(() => setChecking(false))
            },
            children: [
              jsx(Codicon, {
                name: checking ? 'sync' : 'refresh',
                spinning: Boolean(checking),
                className: 'mr-2 text-xs'
              }),
              checking ? 'Checking…' : 'Check engine for updates'
            ]
          }),
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'Unload after idle' }),
          jsx('div', {
            className: NOTE,
            children: state.ok
              ? `Now: ${windowText(current)} after the last utterance`
              : 'Waiting for the agent half'
          }),
          ...WINDOWS.map((w) =>
            jsx(ToggleRow, {
              key: w.seconds,
              icon: Number(current) === w.seconds ? 'check' : 'blank',
              label: `Keep loaded ${w.minutes} min`,
              on: Number(current) === w.seconds,
              onSelect: () => save({ unload_after_seconds: w.seconds })
            })
          ),
          jsx(DropdownMenuSeparator, {}),
          jsx(ToggleRow, {
            icon: Number(current) === 60 ? 'check' : 'blank',
            label: 'Keep loaded 1 min',
            on: Number(current) === 60,
            onSelect: () => save({ unload_after_seconds: 60 })
          }),
          jsx('div', {
            className: NOTE,
            children: 'Applies to the next idle release (the agent re-reads this window within ~2 s).'
          }),
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'Free VRAM now' }),
          jsx(DropdownMenuItem, {
            disabled: busyUnload || !warm || Boolean(state.ok && state.tts_leased),
            onSelect: () => unload(),
            children: [
              jsx(Codicon, {
                name: busyUnload ? 'sync' : 'debug-stop',
                spinning: Boolean(busyUnload),
                className: 'mr-2 text-xs'
              }),
              busyUnload
                ? 'Unloading…'
                : warm
                  ? 'Unload model now'
                  : 'Not loaded'
            ]
          }),
          unloadError
            ? jsx('div', { className: NOTE, children: unloadError })
            : state.ok && state.tts_leased && warm
              ? jsx('div', {
                className: NOTE,
                children: 'A surface holds the engine — release it (stop read-aloud) first.'
              })
              : jsx('div', {
                className: NOTE,
                children: 'Stops the engine process: reclaims weights, KV cache and CUDA context.'
              }),
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'Speech recognition' }),
          jsx(DropdownMenuItem, {
            disabled: busyStt || !state.ok || !state.stt
              || state.stt.loaded === false || Boolean(state.stt_leased),
            onSelect: () => unloadStt(),
            children: [
              jsx(Codicon, {
                name: busyStt ? 'sync' : 'debug-stop',
                spinning: Boolean(busyStt),
                className: 'mr-2 text-xs'
              }),
              busyStt
                ? 'Releasing…'
                : state.stt
                  ? (state.stt.loaded === false ? 'STT not loaded' : 'Unload STT (free RAM)')
                  : 'STT not registered'
            ]
          }),
          sttError
            ? jsx('div', { className: NOTE, children: sttError })
            : state.stt_leased
              ? jsx('div', { className: NOTE, children: 'A recording surface holds the recogniser.' })
              : jsx('div', {
                className: NOTE,
                children: state.stt
                  ? 'SenseVoice is CPU-only: this frees ~323 MB RAM, no VRAM. The voice engine stays loaded.'
                  : 'Enable stt_enabled and set stt.provider: sensevoice to use it.'
              })
        ]
      })
    ]
  })
}

const CHIP_CSS = `
.hermes-zonos-chip { white-space: nowrap; }
.hermes-zonos-chip-icon { font-size: 12px; opacity: .7; }
.hermes-zonos-chip-hot .hermes-zonos-chip-icon { opacity: 1; }
.hermes-zonos-chip-busy .hermes-zonos-chip-icon { opacity: 1; }
.hermes-zonos-chip-offline .hermes-zonos-chip-label { opacity: .6; }
.hermes-zonos-chip-label { white-space: nowrap; }
`

export default {
  id: ID,
  name: 'ZONOS3-Mini',
  defaultEnabled: true,
  register(ctx) {
    const style = document.createElement('style')
    style.textContent = CHIP_CSS
    document.head.append(style)
    ctx.onDispose(() => style.remove())

    ctx.register({
      id: 'chip',
      area: 'statusBar.right',
      order: 31,
      render: () => jsx(ZonosChip, { ctx })
    })
  }
}
