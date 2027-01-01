import { HISTORY_DESCRIPTION_MAX_LENGTH } from '../../../history.js'

export const DIMENSIONS = 256
// Each word sets this many of the dimensions, so that two different words rarely overlap
const NON_ZEROS = 8

const STOPWORDS = new Set(`
  a about above after again against all an and any are as at be because been
  before being below between both but by can could did do does doing down during
  each few for from further get got had has have having he her here hers herself
  him himself his how i if in into is it its itself just many me more most much
  must my myself no nor not now of off on once only or other our ours ourselves
  out over own same she should so some such than that the their theirs them
  themselves then there these they this those through to too under until up us
  very was we were what when where which while who whom why will with would you
  your yours yourself yourselves don doesn didn isn aren won wouldn couldn
  shouldn vs ft feat video videos official new watch part episode full hd 4k
  http https www com youtube subscribe channel
  aber alle allem allen aller alles als also am ander andere anderen anderer
  anderes auch auf aus bei bin bis bist da damit dann das dass dein deine dem
  den denn der des dich die dies diese diesem diesen dieser dieses dir doch
  dort du durch ein eine einem einen einer eines er es etwas für gegen gewesen
  hab habe haben hat hatte hatten hier hin hinter ich ihr ihre ihrem ihren ihrer
  im ist ja jede jedem jeden jeder jedes jetzt kann kein keine man mehr mein
  meine mit muss nach nicht nichts noch nun nur ob oder ohne schon sehr sein
  seine selbst sich sie sind soll sollte sondern sonst über um und uns unser
  unsere unter viel vom von vor war waren warst weg weil weiter welche welchem
  welchen welcher welches wenn werde werden wie wieder wir wird wirst wo wollen
  wollte wurde wurden zu zum zur zwar zwischen neu neue folge
  la le les el los las una un une unos du et en y o e pour que qui est por con
  para uma do da os sur dans avec sans plus
`.trim().split(/\s+/u))

const CJK_REGEX = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}]/u

/**
 * @param {unknown} text
 * @returns {string[]}
 */
export function recommendationTokens(text) {
  if (typeof text !== 'string') return []
  const tokens = []
  for (const word of text.slice(0, 2000).normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}\p{M}]+/gu) ?? []) {
    if (CJK_REGEX.test(word)) {
      // These scripts have no spaces, so overlapping character pairs stand in for words
      const characters = [...word]
      if (characters.length === 1) tokens.push(word)
      for (let i = 1; i < characters.length; i++) tokens.push(characters[i - 1] + characters[i])
    } else if (word.length > 1 && word.length <= 40 && !STOPWORDS.has(word) && !/^\d{1,3}$/.test(word)) {
      // Matches "recipe" with "recipes"
      tokens.push(word.length > 4 && word.endsWith('s') && !word.endsWith('ss') ? word.slice(0, -1) : word)
    }
  }
  return tokens
}

// Descriptions are HTML with links, whose tags, entities and URLs would otherwise become topics
function descriptionText(text) {
  if (typeof text !== 'string') return ''
  // History keeps the first 500 code points of a description, which can end
  // inside one of the tags that local API descriptions use
  if (text.length >= HISTORY_DESCRIPTION_MAX_LENGTH && [...text].length >= HISTORY_DESCRIPTION_MAX_LENGTH) {
    text = text.replace(/<\/?(?:a|b|i|img|s)(?:\s[^>]*)?$/u, ' ')
  }
  // URLs go before entities, which can join their query parameters
  return text.replaceAll(/<\/?[a-z](?:[^>"']|"[^"]*"|'[^']*')*>/giu, ' ')
    .replaceAll(/(?:\bhttps?:\/\/|\bwww\.)\S*/giu, ' ')
    .replaceAll(/&(?:#39|#x27|apos);/giu, "'")
    .replaceAll(/&(?:#\d+|#x[\da-f]+|[a-z]+);/giu, ' ')
}

/**
 * The words that say what a video is about, and how much each one does.
 * @returns {Map<string, number>}
 */
export function recommendationTerms(video) {
  const terms = new Map()
  const add = (tokens, weight) => {
    for (const token of tokens) terms.set(token, Math.max(terms.get(token) ?? 0, weight))
  }
  add(recommendationTokens(descriptionText(video?.description)).slice(0, 80), 0.15)
  if (Array.isArray(video?.keywords)) add(recommendationTokens(video.keywords.join(' ')).slice(0, 80), 0.5)
  add(recommendationTokens(video?.title).slice(0, 80), 1)
  return terms
}

/** Adds the fixed pseudo-random direction of a word. */
function addToken(target, token, weight) {
  let hash = 2166136261
  for (let i = 0; i < token.length; i++) hash = Math.imul(hash ^ token.charCodeAt(i), 16777619)
  for (let i = 0; i < NON_ZEROS; i++) {
    hash = Math.imul(hash ^ (hash >>> 15), 2246822519) + 0x9E3779B9 | 0
    const mixed = hash ^ (hash >>> 13)
    target[mixed & (DIMENSIONS - 1)] += mixed & 0x10000 ? weight : -weight
  }
}

/** @param {Float32Array} a @param {Float32Array} b */
export function dot(a, b) {
  let sum = 0
  for (let i = 0; i < DIMENSIONS; i++) sum += a[i] * b[i]
  return sum
}

/** @param {Float32Array} vector */
export function toUnit(vector) {
  const length = Math.sqrt(dot(vector, vector))
  return length > 0 ? vector.map(value => value / length) : Float32Array.from(vector)
}

/**
 * The known videos and which of them YouTube lists as related to which.
 * YouTube learns from billions of viewers that two subjects are close. One
 * viewer can't, so that comes from the related lists of the watched videos.
 */
export class Corpus {
  #documentFrequency = new Map()
  #ownVectors = new Map()
  #vectors = new Map()

  constructor() {
    /** @type {Map<string, object>} */
    this.videos = new Map()
    /** The watched videos whose related list has a video, and its place there
     * @type {Map<string, { seed: string, rank: number }[]>} */
    this.listedBy = new Map()
  }

  /** Add every video before asking for vectors, which depend on how common each word is. */
  add(video) {
    this.videos.set(video.videoId, video)
    for (const term of recommendationTerms(video).keys()) {
      this.#documentFrequency.set(term, (this.#documentFrequency.get(term) ?? 0) + 1)
    }
    for (const [rank, id] of (video.related ?? []).entries()) {
      const entry = { seed: video.videoId, rank }
      const list = this.listedBy.get(id)
      if (list) list.push(entry)
      else this.listedBy.set(id, [entry])
    }
  }

  /** How much a word says: one that many videos share says little. */
  idf(term) {
    return Math.log(1 + (this.videos.size + 10) / ((this.#documentFrequency.get(term) ?? 0) + 1))
  }

  textVector(text) {
    const vector = new Float32Array(DIMENSIONS)
    for (const token of recommendationTokens(text)) addToken(vector, token, this.idf(token))
    return toUnit(vector)
  }

  #ownVector(video) {
    let vector = this.#ownVectors.get(video)
    if (!vector) {
      vector = new Float32Array(DIMENSIONS)
      for (const [term, weight] of recommendationTerms(video)) addToken(vector, term, weight * this.idf(term))
      if (video.authorId) addToken(vector, `channel:${video.authorId}`, Math.log(11 + this.videos.size) / 2)
      vector = toUnit(vector)
      this.#ownVectors.set(video, vector)
    }
    return vector
  }

  /** @returns {{ seed: string, rank: number }[]} */
  relatedSeeds(video) {
    const listed = this.listedBy.get(video.videoId) ?? []
    const requested = (video.recommendationSources ?? [])
      .filter(({ type, id }) => type === 'related' && !listed.some(({ seed }) => seed === id))
      // Home's requests don't tell the place in the list
      .map(({ id, rank = 10 }) => ({ seed: id, rank }))
    return [...listed, ...requested]
  }

  /**
   * The words of a video blended with those of its neighbors in the related
   * lists, which brings "sourdough" close to "baguette".
   */
  vector(video) {
    let vector = this.#vectors.get(video)
    if (!vector) {
      vector = this.#ownVector(video)
      const neighbors = [
        ...this.relatedSeeds(video).slice(0, 10).map(({ seed }) => seed),
        ...(this.videos.get(video.videoId)?.related ?? []).slice(0, 10),
      ].map(id => this.videos.get(id)).filter(Boolean)
      if (neighbors.length > 0) {
        const blend = new Float32Array(DIMENSIONS)
        for (const neighbor of neighbors) {
          const other = this.#ownVector(neighbor)
          for (let i = 0; i < DIMENSIONS; i++) blend[i] += other[i]
        }
        const unit = toUnit(blend)
        vector = toUnit(vector.map((value, i) => value + unit[i] * 0.6))
      }
      this.#vectors.set(video, vector)
    }
    return vector
  }
}
