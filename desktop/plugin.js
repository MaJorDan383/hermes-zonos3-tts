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
  if (tts === 'warm' || tts === 'unloaded') return 'ZONOS3'
  return `ZONOS3 ${tts || 'unknown'}`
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

/**
 * Pill-button row, Basalt chip style (single-line mode): icon + label, then
 * the options as plain <button>s flowing flush right after the label.
 * stopPropagation + preventDefault keeps the menu open while picking, and
 * onChange fires only for a different option. The selected pill carries a
 * grey highlight (border + tint + weight) — no orange — so the active
 * period/device reads at a glance without a separate readout.
 */
function ToggleRow({ icon, label, value, onChange, title, disabled, beige, purple }) {
  // Load/Unload control as a full-width pill button in the Unsloth popup's
  // pill shape/size (radius 999, 2px 8px, 11px, weight 600). Grey tones by
  // default; `beige` / `purple` give the loaded state a very subtle tint.
  // Icon + label carry the state (Load model / Unload model).
  const on = value !== false
  const tint = on && beige ? 'beige' : on && purple ? 'purple' : null
  return jsx('div', {
    title: title || label,
    onPointerDown: (e) => { e.stopPropagation() },
    style: {
      padding: '2px 8px',
      opacity: disabled ? 0.55 : 1, pointerEvents: disabled ? 'none' : 'auto'
    },
    children: jsx('button', {
      type: 'button',
      onClick: (e) => { e.stopPropagation(); e.preventDefault(); if (!disabled) onChange(!on) },
      style: {
        display: 'flex', alignItems: 'center', gap: 6, width: '100%',
        padding: '2px 8px', borderRadius: 999, fontSize: 11, fontWeight: 600,
        cursor: 'pointer', font: 'inherit', color: 'inherit',
        border: tint === 'beige'
          ? '1px solid rgba(196,176,138,0.45)'
          : tint === 'purple'
            ? '1px solid rgba(167,139,250,0.45)'
            : '1px solid rgba(127,127,127,0.35)',
        background: tint === 'beige'
          ? 'rgba(222,208,180,0.18)'
          : tint === 'purple'
            ? 'rgba(167,139,250,0.16)'
            : 'rgba(127,127,127,0.07)'
      },
      children: [
        jsx(Codicon, { name: icon, className: 'text-xs' }),
        jsx('span', { children: label })
      ]
    })
  })
}

function PillRow({ icon, label, value, options, onChange, disabled, title }) {
  const cur = String(value)
  const pill = (o) => {
    const selected = String(o.value) === cur
    return jsx('button', {
      key: String(o.value),
      type: 'button',
      'aria-pressed': selected,
      onClick: (e) => {
        e.stopPropagation(); e.preventDefault()
        if (!selected) onChange(o.value)
      },
      style: {
        fontSize: 12, padding: '2px 8px', borderRadius: 6, cursor: 'pointer',
        border: selected ? '1px solid rgba(190,190,190,0.75)' : '1px solid rgba(127,127,127,0.35)',
        background: selected ? 'rgba(170,170,170,0.22)' : 'rgba(127,127,127,0.07)',
        color: 'inherit', font: 'inherit',
        fontWeight: selected ? 600 : 400
      },
      children: o.label
    })
  }
  return jsx('div', {
    title,
    style: {
      display: 'flex', alignItems: 'center', gap: 8,
      padding: '2px 8px', fontSize: 13,
      opacity: disabled ? 0.55 : 1, pointerEvents: disabled ? 'none' : 'auto'
    },
    onPointerDown: (e) => { e.stopPropagation() },
    children: [
      icon ? jsx(Codicon, { key: 'ic', name: icon, className: 'shrink-0 text-xs' }) : null,
      label ? jsx('span', { key: 'lb', style: { opacity: 0.85 }, children: label }) : null,
      jsx('span', {
        key: 'pills',
        style: { display: 'flex', gap: 4 },
        children: options.map((o) => pill(o))
      })
    ]
  })
}

/**
 * Speaker glyph for the chip: crossed out when idle, grey outline when warm.
 * Inline SVG (not a Codicon) so the two states read at a glance: an X over
 * the speaker means unloaded, a grey-outlined speaker with waves means warm.
 */
function ChipSpeaker({ warm }) {
  const stroke = warm ? '#9ca3af' : 'currentColor'
  return jsx('svg', {
    viewBox: '0 0 24 24',
    width: 14,
    height: 14,
    fill: 'none',
    stroke,
    strokeWidth: 1.8,
    strokeLinecap: 'round',
    strokeLinejoin: 'round',
    'aria-hidden': true,
    className: 'hermes-zonos-chip-icon',
    children: [
      jsx('path', { d: 'M11 5 6 9H2v6h4l5 4V5z' }),
      warm
        ? [
            jsx('path', { key: 'w1', d: 'M15.5 8.5a5 5 0 0 1 0 7' }),
            jsx('path', { key: 'w2', d: 'M18.5 5.5a9.5 9.5 0 0 1 0 13' })
          ]
        : [
            jsx('path', { key: 'x1', d: 'm4 4 16 16' }),
            jsx('path', { key: 'x2', d: 'M20 4 4 20' })
          ]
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
  const [busyLoad, setBusyLoad] = useState(false)
  const [unloadError, setError] = useState('')
  const [busyStt, setBusyStt] = useState(false)
  const [busySttLoad, setBusySttLoad] = useState(false)
  const [sttError, setSttError] = useState('')
  const [checking, setChecking] = useState(false)
  const [justChecked, setJustChecked] = useState(false)
  const [updating, setUpdating] = useState(false)
  const [updateDetail, setUpdateDetail] = useState('')
  // Optimistic GPU/CPU highlight: the pill flips on click, not on the next
  // 4 s poll. Cleared once the polled backend catches up (or on POST failure).
  const [deviceOverride, setDeviceOverride] = useState(null)

  // Versions are slow-moving, so poll rarely. `fetch=0` keeps the poll off the
  // network; the "Check now" row asks for fetch=1 explicitly.
  const versions = useQuery({
    queryKey: [ID, 'versions'],
    queryFn: () => ctx.rest('/versions'),
    refetchInterval: 300000
  })

  // Automatic update check, once a day (persisted across window loads).
  // Plain polls use the backend's cache; a fetch=1 pass re-pays for
  // git fetch / GitHub API / Hugging Face, so run it at most every 24 h.
  useEffect(() => {
    const DAY_MS = 24 * 60 * 60 * 1000
    const KEY = 'zonos3-versions-last-fetch'
    const autoCheck = () => {
      let last = 0
      try { last = Number(localStorage.getItem(KEY) || 0) } catch { last = 0 }
      if (Date.now() - last < DAY_MS) return
      ctx
        .rest('/versions?fetch=1', { timeoutMs: 60000 })
        .then(() => {
          try { localStorage.setItem(KEY, String(Date.now())) } catch { /* ignore */ }
          versions.refetch()
        })
        .catch(() => { /* keep the cached answer; try again next tick */ })
    }
    autoCheck()
    const timer = setInterval(autoCheck, 15 * 60 * 1000)
    return () => clearInterval(timer)
  }, [])

  // Clear a stale refusal as soon as the engine state changes.
  useEffect(() => {
    setError('')
  }, [status.data && status.data.tts])

  // The unload click spins until the polled state actually lands on
  // 'unloaded' — a stop can take up to ~25 s (terminate wait + probe), so a
  // fixed-length refetch chain used to give up while the engine was still
  // exiting and the chip kept reading warm.
  useEffect(() => {
    if (busyUnload && status.data && status.data.ok
      && status.data.tts === 'unloaded') {
      setBusy(false)
    }
  }, [busyUnload, status.data && status.data.ok, status.data && status.data.tts])

  // Load clicks clear as soon as the polled state lands on warm / loaded,
  // rather than waiting out the whole refetch chain.
  useEffect(() => {
    if (busyLoad && status.data && status.data.ok
      && status.data.tts === 'warm') {
      setBusyLoad(false)
    }
  }, [busyLoad, status.data && status.data.ok, status.data && status.data.tts])

  useEffect(() => {
    if (busySttLoad && status.data && status.data.stt
      && status.data.stt.loaded) {
      setBusySttLoad(false)
    }
  }, [busySttLoad, status.data && status.data.stt && status.data.stt.loaded])

  // The override has served its purpose once the polled backend matches it.
  useEffect(() => {
    if (deviceOverride
      && status.data && status.data.stt
      && ((deviceOverride === 'audiocpp') === (status.data.stt.backend === 'audiocpp'))) {
      setDeviceOverride(null)
    }
  }, [deviceOverride, status.data && status.data.stt && status.data.stt.backend])

  const behindItems = ((versions.data && versions.data.items) || [])
    .filter((it) => it.name !== 'Plugin' && it.state === 'behind')
  const updateWhich = behindItems.length === 1
    ? ({ Engine: 'engine', 'audio.cpp': 'audiocpp', 'TTS model': 'tts-model',
         'SenseVoice model': 'stt-model' }[behindItems[0].name] || 'all')
    : 'all'
  const runUpdate = () => {
    setUpdating(true)
    setUpdateDetail('')
    ctx.rest('/update', { method: 'POST', body: { which: updateWhich }, timeoutMs: 10000 })
      .then(() => {
        const poll = () => ctx.rest('/update-status', { timeoutMs: 10000 })
          .then((s) => {
            if (s && s.state === 'running') { setTimeout(poll, 2000); return }
            setUpdating(false)
            setJustChecked(true)
            setUpdateDetail((s && s.detail) || '')
            versions.refetch()
            status.refetch()
          })
          .catch(() => { setUpdating(false) })
        poll()
      })
      .catch((err) => { setUpdating(false); setUpdateDetail(String((err && err.message) || err)) })
  }
  const state = status.data || { ok: false }
  const offline = !state.ok && Boolean(state.reason)
  const warm = state.ok && state.tts === 'warm'
  const sttLoaded = Boolean(state.ok && state.stt && state.stt.loaded)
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
        // The engine stops on the agent's next poll (~1 s), then exits —
        // terminate wait plus socket probe can run to ~25 s. Keep refetching
        // until the state lands on 'unloaded' (the effect above clears the
        // spinner); the 40-try cap is only a safety net for a wedged stop.
        let tries = 0
        const tick = () => {
          status.refetch().finally(() => {
            tries += 1
            if (tries < 40) window.setTimeout(tick, 700)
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

  const loadModel = () => {
    setBusyLoad(true)
    ctx
      .rest('/load', { method: 'POST' })
      .then(() => {
        // The engine warms on the agent's next poll (~1 s) then takes ~14 s to
        // come up. Keep refetching until the state lands on 'warm'.
        let tries = 0
        const tick = () => {
          status.refetch().finally(() => {
            tries += 1
            if (tries < 40) window.setTimeout(tick, 700)
            else setBusyLoad(false)
          })
        }
        window.setTimeout(tick, 400)
      })
      .catch((err) => {
        setBusyLoad(false)
        setError(String((err && err.message) || err || 'load failed'))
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

  const loadStt = () => {
    setBusySttLoad(true)
    ctx
      .rest('/stt/load', { method: 'POST' })
      .then(() => {
        // Warming takes ~1-6 s (session build + warm decode); keep refetching
        // until the state lands on loaded.
        let tries = 0
        const tick = () => {
          status.refetch().finally(() => {
            tries += 1
            if (tries < 12) window.setTimeout(tick, 700)
            else setBusySttLoad(false)
          })
        }
        window.setTimeout(tick, 400)
      })
      .catch((err) => {
        setBusySttLoad(false)
        setSttError(String((err && err.message) || err || 'load failed'))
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
            busy || busyUnload
              ? jsx(Codicon, {
                name: 'sync',
                spinning: true,
                className: 'hermes-zonos-chip-icon'
              })
              : jsx('span', {
                className: warm ? 'hermes-zonos-chip-ring' : undefined,
                children: jsx(ChipSpeaker, { warm })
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
          jsx('div', { className: MENU_LABEL, children: "WEB UI's" }),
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
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'Versions' }),
          // Plugin itself auto-updates via Hermes — only the TTS/STT engines
          // and models belong here.
          // One compact row per TTS/STT engine or model. The row's `title`
          // carries the backend note; a behind row marks itself with the
          // warning arrow, and the action button below names what it installs.
          ...((versions.data && versions.data.items) || [])
            .filter((it) => it.name !== 'Plugin')
            .map((it) =>
            jsx('div', {
              key: it.name,
              className: 'flex items-baseline gap-1.5 px-2 text-[0.6875rem]',
              title: it.note || undefined,
              children: [
                jsx('span', { className: 'w-24 shrink-0 truncate text-muted-foreground', children: it.name }),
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
          behindItems.length > 0 && !checking
            ? jsx(DropdownMenuItem, {
              disabled: Boolean(updating),
              className: 'font-bold text-(--ui-warning, #d19a66)',
              onSelect: (e) => {
                if (e && e.preventDefault) e.preventDefault()
                if (!updating) runUpdate()
              },
              children: [
                jsx(Codicon, {
                  name: updating ? 'sync' : 'arrow-up',
                  spinning: Boolean(updating),
                  className: 'mr-2 text-xs'
                }),
                updating
                  ? `Update ${behindItems.length === 1 ? behindItems[0].name : 'all'}`
                  : 'Update Available'
              ]
            })
            : jsx(DropdownMenuItem, {
              disabled: Boolean(checking) || Boolean(updating),
              onSelect: (e) => {
                if (e && e.preventDefault) e.preventDefault()
                setChecking(true)
                ctx
                  .rest('/versions?fetch=1', { timeoutMs: 60000 })
                  .then(() => {
                    try { localStorage.setItem('zonos3-versions-last-fetch', String(Date.now())) } catch { /* ignore */ }
                    setJustChecked(true)
                    versions.refetch()
                  })
                  .catch(() => { setJustChecked(false) })
                  .finally(() => setChecking(false))
              },
              children: [
                jsx(Codicon, {
                  name: checking ? 'sync' : justChecked && behindItems.length === 0 ? 'check' : 'refresh',
                  spinning: Boolean(checking),
                  className: 'mr-2 text-xs'
                }),
                checking ? 'Checking…'
                  : justChecked && behindItems.length === 0 ? 'Up to date'
                  : 'Check for updates'
              ]
            }),
          updateDetail
            ? jsx('div', { className: NOTE, children: updateDetail })
            : null,
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'Voice' }),
          jsx(VoicePicker, { ctx, status: state }),
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'SenseVoice STT' }),
          jsx(PillRow, {
            icon: 'vm',
            label: 'SenseVoice device',
            value: deviceOverride || (state.stt && state.stt.backend === 'audiocpp' ? 'audiocpp' : 'cpu'),
            options: [
              { value: 'audiocpp', label: 'GPU' },
              { value: 'cpu', label: 'CPU' }
            ],
            onChange: (v) => {
              setDeviceOverride(v)
              ctx.rest("/settings", { method: "POST", body: { stt_device: v } })
                .then(() => status.refetch())
                .catch((err) => {
                  setDeviceOverride(null)
                  setSttError(String((err && err.message) || err || 'device switch failed'))
                })
            },
            disabled: !state.stt || Boolean(state.stt_leased),
            title: 'GPU runs SenseVoice on the audio.cpp server; CPU uses the local ONNX model. Switching applies immediately.'
          }),
          jsx(ToggleRow, {
            icon: sttLoaded ? 'debug-stop' : 'play',
            label: sttLoaded ? 'Unload model' : 'Load model',
            value: sttLoaded,
            purple: true,
            disabled: !state.ok || !state.stt || busyStt || busySttLoad
              || Boolean(state.stt_leased),
            onChange: (next) => { if (next) { loadStt() } else { unloadStt() } },
            title: sttLoaded
              ? 'Unload the SenseVoice recogniser now, freeing its RAM (and the audio.cpp server on GPU). It warms again on the next utterance.'
              : 'Load the SenseVoice recogniser now (no lease taken — the idle-unload window still applies).'
          }),
          sttError
            ? jsx('div', { className: NOTE, children: sttError })
            : state.stt_leased
              ? jsx('div', { className: NOTE, children: 'A recording surface holds the recogniser.' })
              : null,
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'Idle Unload After' }),
          jsx(PillRow, {
            icon: null,
            label: '',
            value: current === undefined ? '' : String(current),
            options: WINDOWS.map((w) => ({
              value: String(w.seconds),
              label: `${w.minutes}m`
            })),
            onChange: (v) => save({ unload_after_seconds: Number(v) }),
            disabled: !state.ok,
            title: 'Idle auto-unload: the engine releases VRAM after this many minutes without an utterance. Applies to the next idle release (the agent re-reads this window within ~2 s).'
          }),
          jsx(DropdownMenuSeparator, {}),
          jsx('div', { className: MENU_LABEL, children: 'ZONOS3 TTS' }),
          jsx(ToggleRow, {
            icon: warm ? 'debug-stop' : 'play',
            label: warm ? 'Unload model' : 'Load model',
            value: warm,
            beige: true,
            disabled: !state.ok || busyUnload || busyLoad
              || Boolean(state.ok && state.tts_leased),
            onChange: (next) => { if (next) { loadModel() } else { unload() } },
            title: warm
              ? 'Unload the ZONOS3 engine now, freeing weights, KV cache and CUDA context. The engine warms again on the next utterance.'
              : 'Load the ZONOS3 engine now (no lease taken — the idle-unload window still applies).'
          }),
          unloadError
            ? jsx('div', { className: NOTE, children: unloadError })
            : null,
        ]
      })
    ]
  })
}

const CHIP_CSS = `
.hermes-zonos-chip { white-space: nowrap; border: 1px solid transparent; border-radius: 999px; }
.hermes-zonos-chip-icon { font-size: 12px; opacity: .7; }
.hermes-zonos-chip-ring { display: inline-flex; border: 1px solid #9ca3af; border-radius: 999px; padding: 1px; }
.hermes-zonos-chip-hot { border: 1px solid #9ca3af; }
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
