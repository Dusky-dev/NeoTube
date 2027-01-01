import { DIMENSIONS, dot, recommendationTerms, recommendationTokens, toUnit } from './text.js'

export const HOUR = 3_600_000
export const DAY = 24 * HOUR

const INTEREST_HALF_LIFE = 30 * DAY
const SESSION_HALF_LIFE = 3 * HOUR
const SEARCH_HALF_LIFE = 7 * DAY
export const IMPRESSION_HALF_LIFE = 7 * DAY

const MAX_INTERESTS = 24
// A video at least this similar to an interest belongs to it
const SAME_INTEREST = 0.2

/** What explicit signals are worth. A video watched to its end is worth about 1. */
const SIGNAL_REWARDS = { positive: 1.5, favorite: 1.2, save: 0.6, dismiss: -1.5, blockChannel: -1.5 }

/**
 * @typedef {object} LearningEvent
 * @property {'impression' | 'click' | 'watch' | 'search' | 'positive' | 'favorite' | 'save' | 'dismiss' | 'blockChannel'} type
 * @property {number} at
 * @property {object} [video]
 * @property {number} [seconds] played, for a watch
 * @property {boolean} [auto] whether autoplay started the watch
 * @property {boolean} [inferred] whether the watch comes from the history, not from observed playback
 * @property {number} [position] in the feed, for an impression
 * @property {object} [record] the evidence an observed event comes from
 * @property {string} [query]
 */

export const decay = (age, halfLife) => 2 ** (-Math.max(0, age) / halfLife)

/** Night, morning, afternoon and evening, separately for workdays and the weekend */
function timeSlot(at) {
  const date = new Date(at)
  return Math.floor(date.getHours() / 6) + (date.getDay() % 6 === 0 ? 4 : 0)
}

/** What a playback says about the video: from -0.4 when left at once to 1.3 for finishing something long. */
export function watchReward({ seconds = 0, video, auto, inferred }) {
  const length = video.lengthSeconds || 600
  const fraction = Math.min(1, seconds / length)
  let reward = seconds < 20 && fraction < 0.25
    ? -0.4
    : fraction + 0.3 * Math.min(1, Math.log2(1 + seconds / 60) / 6)
  // The history can lack the progress, which doesn't mean that the video was left
  if (inferred) reward = Math.max(0.05, reward)
  if (video.isShort) reward *= 0.45
  // The viewer didn't choose it
  return reward > 0 && auto ? reward * 0.6 : reward
}

/**
 * What the evidence says about the viewer. It is never saved, but rebuilt by
 * replaying the evidence, so deleted evidence is truly forgotten. Replaying in
 * order also lets the ranker learn from what was known at each impression.
 */
export class Profile {
  /** @param {import('./text.js').Corpus} corpus @param {Iterable<string>} subscriptions */
  constructor(corpus, subscriptions) {
    this.corpus = corpus
    this.subscriptions = new Set(subscriptions)
    /** @type {{ sum: Float32Array, unit: Float32Array, weight: number, at: number, words: Map<string, number>, slots: Float32Array }[]} */
    this.interests = []
    /** @type {Profile['interests']} */
    this.dislikes = []
    this.session = { sum: new Float32Array(DIMENSIONS), unit: new Float32Array(DIMENSIONS), at: 0 }
    /** @type {{ query: string, at: number, unit: Float32Array, words: Set<string> }[]} */
    this.searches = []
    /** @type {Map<string, { name: string, reward: number, at: number, watches: number, lastWatch: number, fractions: number, ignored: number, ignoredAt: number }>} */
    this.channels = new Map()
    /** @type {Map<string, { video: object, reward: number, at: number, ignored: number, ignoredAt: number }>} */
    this.videos = new Map()
    this.slots = new Float32Array(8)
    this.duration = { mean: Math.log(600), variance: 1, weight: 2 }
    this.lastWatched = null
  }

  #channel({ authorId, author }) {
    let channel = this.channels.get(authorId)
    if (!channel) {
      channel = { name: '', reward: 0, at: 0, watches: 0, lastWatch: 0, fractions: 0, ignored: 0, ignoredAt: 0 }
      this.channels.set(authorId, channel)
    }
    if (author) channel.name = author
    return channel
  }

  #video(video) {
    let entry = this.videos.get(video.videoId)
    if (!entry) {
      entry = { video, reward: 0, at: 0, ignored: 0, ignoredAt: 0 }
      this.videos.set(video.videoId, entry)
    }
    return entry
  }

  /** @param {LearningEvent} event */
  apply(event) {
    const { type, at, video } = event
    if (type === 'search') {
      this.searches.push({ query: event.query, at, unit: this.corpus.textVector(event.query), words: new Set(recommendationTokens(event.query)) })
    } else if (type === 'impression') {
      // It counts as ignored until a click takes that back
      for (const entry of [this.#video(video), ...(video.authorId ? [this.#channel(video)] : [])]) {
        entry.ignored = entry.ignored * decay(at - entry.ignoredAt, IMPRESSION_HALF_LIFE) + 1
        entry.ignoredAt = at
      }
    } else if (type === 'click') {
      this.#video(video).ignored = 0
      if (video.authorId) this.#channel(video).ignored *= 0.3
    } else if (type === 'watch') {
      this.#watch(event)
    } else {
      this.#learn(video, SIGNAL_REWARDS[type], at)
    }
  }

  #watch(event) {
    const { at, video, seconds = 0 } = event
    const reward = watchReward(event)
    this.#video(video).ignored = 0
    if (video.authorId) {
      const channel = this.#channel(video)
      channel.watches++
      channel.lastWatch = at
      channel.fractions += Math.min(1, seconds / (video.lengthSeconds || 600))
    }
    if (reward > 0) {
      this.slots[timeSlot(at)] += reward
      if (video.lengthSeconds > 0 && !event.auto) {
        const duration = this.duration
        duration.weight = Math.min(50, duration.weight + reward)
        const rate = reward / duration.weight
        const difference = Math.log(video.lengthSeconds) - duration.mean
        duration.mean += rate * difference
        duration.variance = Math.max(0.15, (1 - rate) * (duration.variance + rate * difference * difference))
      }
    }
    this.#learn(video, reward, at)
    this.lastWatched = video
  }

  #learn(video, reward, at) {
    const entry = this.#video(video)
    entry.reward += reward
    entry.at = at
    if (video.authorId) {
      const channel = this.#channel(video)
      channel.reward = channel.reward * decay(at - channel.at, INTEREST_HALF_LIFE) + reward
      channel.at = at
    }
    // Evidence without text, such as hidden music, only suppresses its video and channel
    if (!video.title) return
    const vector = this.corpus.vector(video)
    const session = this.session
    const factor = decay(at - session.at, SESSION_HALF_LIFE)
    for (let i = 0; i < DIMENSIONS; i++) session.sum[i] = session.sum[i] * factor + vector[i] * reward
    session.unit = toUnit(session.sum)
    session.at = at
    this.#updateInterest(reward > 0 ? this.interests : this.dislikes, video, vector, Math.abs(reward), at)
  }

  // Taste is a set of separate interests. The average of cooking and car
  // repair would recommend things in between that nobody wants.
  #updateInterest(list, video, vector, weight, at) {
    let interest = null
    let bestSimilarity = SAME_INTEREST
    for (const candidate of list) {
      const similarity = dot(candidate.unit, vector)
      if (similarity > bestSimilarity) { interest = candidate; bestSimilarity = similarity }
    }
    if (!interest) {
      if (list.length >= MAX_INTERESTS) {
        const strengths = list.map(candidate => candidate.weight * decay(at - candidate.at, INTEREST_HALF_LIFE))
        list.splice(strengths.indexOf(Math.min(...strengths)), 1)
      }
      interest = { sum: new Float32Array(DIMENSIONS), unit: vector, weight: 0, at, words: new Map(), slots: new Float32Array(8) }
      list.push(interest)
    }
    const factor = decay(at - interest.at, INTEREST_HALF_LIFE)
    interest.weight = interest.weight * factor + weight
    for (let i = 0; i < DIMENSIONS; i++) interest.sum[i] = interest.sum[i] * factor + vector[i] * weight
    interest.unit = toUnit(interest.sum)
    interest.at = at
    interest.slots[timeSlot(at)] += weight
    for (const [word, value] of interest.words) interest.words.set(word, value * factor)
    for (const [word, share] of recommendationTerms(video)) {
      // The words of a description are too loosely connected to name an interest
      if (share >= 0.5) interest.words.set(word, (interest.words.get(word) ?? 0) + weight * share)
    }
    if (interest.words.size > 150) {
      interest.words = new Map([...interest.words].sort((a, b) => b[1] - a[1]).slice(0, 80))
    }
  }

  /** The words that name an interest: common within it, rare elsewhere. */
  interestWords(interest, count) {
    return [...interest.words]
      .map(([word, weight]) => [word, weight * this.corpus.idf(word)])
      .sort((a, b) => b[1] - a[1])
      .slice(0, count)
      .map(([word]) => word)
  }

  /** The interests by their strength now, from 0 to 1 */
  rankedInterests(now) {
    const ranked = this.interests
      .map(interest => ({ interest, strength: interest.weight * decay(now - interest.at, INTEREST_HALF_LIFE) }))
      .sort((a, b) => b.strength - a.strength)
    const strongest = ranked[0]?.strength || 1
    return ranked.map(({ interest, strength }) => ({ interest, strength: strength / strongest }))
  }

  channelStrength(channelId, now) {
    const channel = this.channels.get(channelId)
    return channel ? channel.reward * decay(now - channel.at, INTEREST_HALF_LIFE) : 0
  }

  /** What depends only on the time, worked out once for many videos */
  context(now) {
    const slot = timeSlot(now)
    const usual = (this.slots[slot] + 1) / (this.slots.reduce((sum, value) => sum + value, 0) + 8)
    return {
      now,
      interests: this.rankedInterests(now).map(({ interest, strength }) => ({
        interest,
        // Strong interests matter more, without drowning out the small ones
        strength: 0.5 + 0.5 * Math.sqrt(strength),
        // Above 0 when this is watched at this time of day more than other things are
        timeFit: Math.tanh(Math.log((interest.slots[slot] + 4 * usual) /
          (interest.slots.reduce((sum, value) => sum + value, 0) + 4) / usual)),
      })),
      dislikes: this.dislikes.map(interest => ({
        interest,
        strength: Math.min(1, interest.weight * decay(now - interest.at, INTEREST_HALF_LIFE) / 1.5),
      })),
      sessionStrength: decay(now - this.session.at, SESSION_HALF_LIFE),
      searches: this.searches.slice(-20).map(search => ({ search, strength: decay(now - search.at, SEARCH_HALF_LIFE) })),
    }
  }
}
