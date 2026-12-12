const $ = selector => document.querySelector(selector)
const players = new Map()
const source = $('#original')
const result = $('#result')
const style = $('#style')
const bars = $('#bars')
const generate = $('#generate')
const statusLabel = $('#status')
let library, song, upload, reference, ready = false, preparing = false, run = null

function cover(canvas, hue, phase) {
  const ctx = canvas.getContext('2d')
  const size = canvas.width
  const gradient = ctx.createLinearGradient(0, 0, size * .5, size)
  gradient.addColorStop(0, `hsl(${hue + 36} 95% 91%)`)
  gradient.addColorStop(.58, `hsl(${hue + 9} 96% 76%)`)
  gradient.addColorStop(1, `hsl(${hue} 75% 38%)`)
  ctx.fillStyle = gradient
  ctx.fillRect(0, 0, size, size)
  for (let i = 0; i < 6; i++) {
    ctx.fillStyle = `hsla(${hue - 3 * i} 80% ${68 - i * 8}% / .75)`
    ctx.beginPath()
    for (let x = 0; x <= size; x++) {
      const y = 44 + i * 12 + 15 * Math.sin(phase + x / 33 + i * .77) + 10 * Math.cos(x / 23 - i)
      ctx.lineTo(x, y)
    }
    ctx.lineTo(size, size)
    ctx.lineTo(0, size)
    ctx.fill()
  }
  const frame = ctx.getImageData(0, 0, size, size)
  for (let i = 0; i < frame.data.length; i += 4) {
    const grain = Math.random() * 40 - 20
    for (let c = 0; c < 3; c++) frame.data[i + c] += grain
  }
  ctx.putImageData(frame, 0, 0)
}

function drawRoll(player) {
  const {canvas, clip, audio} = player
  const width = canvas.clientWidth, height = canvas.clientHeight
  if (!width || !height) return
  const scale = window.devicePixelRatio || 1
  canvas.width = width * scale
  canvas.height = height * scale
  const ctx = canvas.getContext('2d')
  ctx.scale(scale, scale)
  if (!clip) {
    ctx.fillStyle = '#aaa9b3'
    for (let x = 0; x < width; x += 4) {
      const t = x / width
      for (let row = -13; row <= 13; row++) {
        const y = height * (.5 + .11 * Math.sin(7 * t + row / 16) + .075 * Math.sin(13 * t - row / 11) + row * .013)
        ctx.globalAlpha = Math.sin(t * Math.PI) * (1 - Math.abs(row) / 15) * .85
        ctx.fillRect(x, y, 1.4, 1.4)
      }
    }
    return
  }
  if (!Number.isFinite(audio.duration)) return
  const all = [...players.values()].flatMap(item => item.clip?.notes ?? [])
  const pitches = all.map(note => note[2])
  const lo = Math.min(...pitches) - 5, hi = Math.max(...pitches) + 5
  const px = width / audio.duration
  const step = height / (hi - lo)
  ctx.fillStyle = '#ececed'
  for (let x = 0; x < width; x += px) ctx.fillRect(Math.floor(x), 0, .8, height)
  for (let y = hi % 12; y < hi - lo; y += 12) ctx.fillRect(0, Math.floor(y * step), width, .8)
  ctx.fillStyle = player === players.get(result) ? '#6045b8' : '#1f1f22'
  for (const [start, end, pitch, velocity] of clip.notes) {
    ctx.globalAlpha = .35 + .65 * velocity / 127
    ctx.beginPath()
    ctx.roundRect(start * px, (hi - pitch) * step, Math.max(2.5, (end - start) * px - .6), Math.min(5, Math.max(2, step * .88)), 1.3)
    ctx.fill()
  }
}

function redraw() {
  for (const player of players.values()) if (player.canvas) drawRoll(player)
}

function format(seconds) {
  const n = Math.round(seconds)
  return `${Math.floor(n / 60)}:${String(n % 60).padStart(2, '0')}`
}

function pauseAll(except) {
  for (const {audio} of players.values()) if (audio !== except) audio.pause()
}

function playerFor(card, name, recording) {
  const template = $('#player').content.cloneNode(true)
  if (recording) {
    template.querySelector('.roll').remove()
    template.querySelector('details').remove()
  }
  card.append(template)
  const audio = card.querySelector('audio')
  const links = card.querySelectorAll('a')
  const button = card.querySelector('.play')
  const slider = card.querySelector('input[type=range]')
  const cursor = card.querySelector('.cursor')
  const canvas = card.querySelector('.roll canvas')
  const player = {audio, canvas, clip: null}
  players.set(card, player)
  slider.setAttribute('aria-label', `Seek ${name}`)
  let frame, wasPlaying
  function update() {
    const playing = !audio.paused
    const duration = Number.isFinite(audio.duration) ? audio.duration : 0
    const ratio = duration ? audio.currentTime / duration : 0
    if (playing !== wasPlaying) {
      wasPlaying = playing
      button.setAttribute('aria-label', `${playing ? 'Pause' : 'Play'} ${name}`)
      button.querySelector('use').setAttribute('href', playing ? '#pause' : '#play')
    }
    slider.value = ratio * 1000
    slider.style.setProperty('--played', `${ratio * 100}%`)
    card.querySelector('time').textContent = format(playing || (ratio > 0 && !audio.ended) ? audio.currentTime : duration)
    if (cursor) {
      cursor.hidden = !ratio || audio.ended
      cursor.style.left = `${ratio * 100}%`
    }
    cancelAnimationFrame(frame)
    if (playing) frame = requestAnimationFrame(update)
  }
  button.onclick = async () => {
    if (!audio.paused) return audio.pause()
    pauseAll(audio)
    try { await audio.play() } catch (error) {
      if (error.name !== 'AbortError') message('Unable to play this clip. Try generating it again.')
    }
  }
  audio.onplay = audio.onpause = audio.onseeked = update
  audio.onloadedmetadata = () => {
    button.disabled = slider.disabled = false
    update()
    if (canvas) redraw()
  }
  audio.onerror = () => {
    button.disabled = slider.disabled = true
    if (audio.hasAttribute('src')) message('Audio unavailable. Reload the page or try another song.')
  }
  slider.oninput = () => { audio.currentTime = slider.value / 1000 * audio.duration }
  if (canvas) {
    canvas.onclick = event => {
      if (player.clip && Number.isFinite(audio.duration)) audio.currentTime = event.offsetX / canvas.clientWidth * audio.duration
    }
    new ResizeObserver(() => drawRoll(player)).observe(canvas)
  }
  player.load = async clip => {
    audio.pause()
    button.disabled = slider.disabled = true
    const extensions = ['.wav', '.mid']
    const files = clip && await Promise.all(extensions.map(async ext => {
      const response = await fetch(clip.url + ext)
      if (!response.ok) throw new Error((await response.json()).error)
      return response.blob()
    }))
    player.clip = clip
    card.classList.toggle('loaded', Boolean(clip))
    links.forEach((link, index) => {
      if (link.hasAttribute('href')) URL.revokeObjectURL(link.href)
      if (clip) {
        link.href = URL.createObjectURL(files[index])
        link.download = clip.name + extensions[index]
      } else {
        link.removeAttribute('href')
      }
    })
    if (clip) {
      audio.src = links[0].href
    } else {
      audio.removeAttribute('src')
      audio.load()
    }
    update()
    redraw()
  }
  update()
  if (recording) audio.src = `/examples/${recording}`
  return player
}

const original = playerFor(source, 'original')
const arranged = playerFor(result, 'arrangement')
for (const [file, name] of Object.entries({source: 'Original', reference: 'Rock reference', layered: 'Rock arrangement', reference_b: 'Jazz reference', morph: 'Rock to jazz', g2g: 'Groove2Groove', pilot_layered: 'Original pilot'})) {
  const row = document.createElement('div')
  row.className = 'recording'
  row.appendChild(document.createElement('strong')).textContent = name
  $('#recordings').append(row)
  playerFor(row, name, file)
}

function message(text = '') {
  $('#message').textContent = text
}

function controls() {
  const locked = preparing || Boolean(run)
  for (const el of document.querySelectorAll('.heading button, .heading select, #bars')) el.disabled = locked
  $('#random').disabled = locked || !library || Object.keys(library.songs).length < 2
  generate.disabled = !ready || !original.clip || preparing
  generate.querySelector('span').textContent = run ? 'Stop' : 'Generate'
  generate.querySelector('use').setAttribute('href', run ? '#stop' : '#mark')
  $('#working').hidden = !run
}

function form() {
  const data = new FormData()
  data.set('bars', bars.value)
  if (upload) data.set('source', upload)
  else data.set('song', song)
  return data
}

async function post(route, data, signal) {
  const response = await fetch('/api/' + route, {method: 'POST', headers: {'X-Studio': '1'}, body: data, signal})
  if (!response.ok) throw new Error((await response.json()).error)
  return response
}

async function preview() {
  preparing = true
  message()
  original.load(null)
  arranged.load(null)
  controls()
  $('#song').textContent = upload?.name ?? library.songs[song]
  cover(source.querySelector('.art'), 18, upload ? upload.size : Number(song))
  try {
    const response = await post('preview', form())
    await original.load(await response.json())
  } catch (error) {
    message(error.message)
  } finally {
    preparing = false
    controls()
  }
}

function target() {
  const [mode, genre] = style.value.split(':')
  return {mode, genre}
}

function changeStyle() {
  arranged.load(null)
  message()
  const {genre} = target()
  $('#style-name').textContent = reference ? reference.name : style.selectedOptions[0].text
  const hue = {jazz: 253, rock: 4, country: 120, classical: 205, pop: 312, traditional: 170}
  cover(result.querySelector('.art'), hue[genre], reference?.size ?? genre.length)
}

$('#random').onclick = () => {
  const choices = Object.keys(library.songs).filter(key => key !== song)
  song = choices[Math.floor(Math.random() * choices.length)]
  upload = null
  preview()
}
$('#pick').onclick = $('#upload-song').onclick = () => $('#file').click()
$('#upload-reference').onclick = () => $('#reference').click()
$('#file').onchange = event => {
  if (!event.target.files.length) return
  upload = event.target.files[0]
  event.target.value = ''
  preview()
}
$('#reference').onchange = event => {
  if (!event.target.files.length) return
  reference = event.target.files[0]
  event.target.value = ''
  let custom = $('#custom')
  if (!custom) {
    custom = new Option()
    custom.id = 'custom'
    style.prepend(custom)
  }
  custom.text = reference.name
  custom.value = 'custom:' + target().genre
  custom.selected = true
  changeStyle()
}
style.onchange = () => {
  if (target().mode !== 'custom') {
    reference = null
    $('#custom')?.remove()
  }
  changeStyle()
}
bars.onchange = () => { if (song || upload) preview() }

function progress(stage, percent) {
  $('#stage').textContent = stage
  $('#percent').textContent = percent + '%'
  $('progress').value = percent
}

generate.onclick = async () => {
  if (run) {
    const current = run
    if (!current.token) return current.abort()
    generate.disabled = true
    try { await post('stop/' + current.token) } catch { current.abort() }
    return
  }
  message()
  const data = form()
  const {mode, genre} = target()
  data.set('genre', genre)
  data.set('mode', mode)
  if (reference) data.set('reference', reference)
  run = new AbortController()
  arranged.load(null)
  progress('Preparing', 0)
  controls()
  try {
    const response = await post('generate', data, run.signal)
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
    let buffer = ''
    while (true) {
      const {done, value} = await reader.read()
      if (done) break
      const lines = (buffer + value).split('\n')
      buffer = lines.pop()
      for (const line of lines) {
        const item = JSON.parse(line)
        if (item.token) {
          run.token = item.token
          continue
        }
        if (item.stopped) return
        if (item.error) throw new Error(item.error)
        if (item.clip) await arranged.load(item.clip)
        else progress(item.stage, item.percent)
      }
    }
    if (!arranged.clip) throw new Error('Transfer interrupted. Please try again.')
  } catch (error) {
    if (error.name !== 'AbortError') message(error.message)
  } finally {
    run = null
    controls()
  }
}

for (const button of document.querySelectorAll('nav button')) {
  button.onclick = () => {
    pauseAll()
    for (const other of document.querySelectorAll('nav button')) {
      other.setAttribute('aria-pressed', other === button)
      $('#' + other.dataset.page).hidden = other !== button
    }
  }
}
document.addEventListener('click', event => {
  for (const menu of document.querySelectorAll('details')) if (!menu.querySelector('summary').contains(event.target)) menu.open = false
})
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') for (const menu of document.querySelectorAll('details')) menu.open = false
})

async function init() {
  preparing = true
  controls()
  const loading = fetch('/api/model')
  library = await (await fetch('/api/library')).json()
  for (const [mode, title, genres] of [['reference', 'Reference tracks', library.references], ['quick', 'Quick presets', library.genres]]) {
    if (!genres.length) continue
    const group = document.createElement('optgroup')
    group.label = title
    for (const genre of genres) {
      const name = genre[0].toUpperCase() + genre.slice(1)
      group.append(new Option(name + (mode === 'quick' ? ' · Quick' : ''), `${mode}:${genre}`))
    }
    style.append(group)
  }
  changeStyle()
  song = library.songs['004'] ? '004' : Object.keys(library.songs)[0]
  if (song) preview()
  else {
    preparing = false
    controls()
  }
  const response = await loading
  if (!response.ok) throw new Error((await response.json()).error)
  ready = true
  statusLabel.className = 'ready'
  statusLabel.textContent = 'Model ready'
  controls()
}
init().catch(error => {
  statusLabel.className = 'error'
  statusLabel.textContent = 'Unavailable'
  message(error.message)
})
