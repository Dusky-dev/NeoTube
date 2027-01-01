import { dot } from './text.js'
import { DAY, decay, HOUR, IMPRESSION_HALF_LIFE, watchReward } from './profile.js'

/** @import { LearningEvent, Profile } from './profile.js' */

const FEATURES = [
  'position', 'bias',
  'interest', 'session', 'search', 'dislike', 'timeFit',
  'channel', 'channelFinish', 'channelRecent', 'channelIgnored', 'subscribed',
  'related', 'relatedToCurrent', 'nextInSeries',
  'fresh', 'new', 'age', 'popular', 'trending', 'lengthFit', 'long',
  'ignored', 'short', 'music',
]
/** @type {Record<string, number>} */
export const FEATURE = Object.fromEntries(FEATURES.map((name, index) => [name, index]))

/**
 * What the ranker predicts, and what it believes before it has seen anything.
 * YouTube starts from billions of examples. This starts from these weights and
 * moves away from them as this viewer's own behavior says otherwise.
 */
const PRIORS = {
  // Will it be clicked?
  click: {
    position: -1,
    bias: -3.2,
    interest: 3,
    session: 1.2,
    search: 1,
    dislike: -2.5,
    timeFit: 0.4,
    channel: 1.6,
    channelRecent: 0.4,
    channelIgnored: -0.8,
    subscribed: 0.6,
    related: 1,
    relatedToCurrent: 3.5,
    nextInSeries: 1,
    fresh: 0.5,
    new: 0.3,
    popular: 0.3,
    trending: 0.4,
    lengthFit: 0.3,
    ignored: -1.8,
  },
  // How long will it be watched? A logistic regression whose clicks are weighted
  // by watch time predicts the expected watch time, as in YouTube's 2016 paper.
  // It counts doublings of the minutes, so that length alone doesn't win.
  watch: {
    position: -1,
    bias: -2.6,
    interest: 3.2,
    session: 1,
    search: 0.8,
    dislike: -3,
    timeFit: 0.4,
    channel: 1.8,
    channelFinish: 0.6,
    channelRecent: 0.3,
    channelIgnored: -0.8,
    subscribed: 0.5,
    related: 1,
    relatedToCurrent: 3.5,
    nextInSeries: 1.2,
    fresh: 0.4,
    new: 0.2,
    popular: 0.2,
    trending: 0.3,
    lengthFit: 0.6,
    long: 0.5,
    ignored: -1.8,
  },
  // How much of it, once opened?
  finish: {
    bias: -0.4, interest: 1, dislike: -1, channel: 0.5, channelFinish: 1, lengthFit: 0.8, long: -1, short: 0.5, nextInSeries: 0.5,
  },
  // Will it have been worth it?
  satisfied: {
    bias: -1, interest: 1.5, dislike: -2.5, channel: 1.2, channelFinish: 0.8, related: 0.3, subscribed: 0.4, popular: 0.2,
  },
  // Will it be dismissed, or left right away?
  rejected: { bias: -3, interest: -1, dislike: 4, channel: -1, channelIgnored: 0.8, ignored: 0.6 },
}
const HEADS = /** @type {(keyof typeof PRIORS)[]} */ (Object.keys(PRIORS))

const LEARNING_RATE = 0.3
const EPOCHS = 8
const EXAMPLE_HALF_LIFE = 90 * DAY
// A click or playback this long after an impression still counts as its result
const ATTRIBUTION_WINDOW = 2 * HOUR

const sigmoid = value => 1 / (1 + Math.exp(-value))
const clamp = (value, min = 0, max = 1) => Math.min(max, Math.max(min, value))

/** Whether the second title looks like the episode after the first. */
function isNextEpisode(title, next) {
  const numbers = text => text.match(/\d+/g)?.map(Number) ?? []
  const parts = text => text.toLowerCase().replaceAll(/\d+/g, '#').split(/[|:\-–—]/u).map(part => part.trim()).filter(part => part.length > 3)
  const nextNumbers = numbers(next)
  // Higher numbers are usually years
  return numbers(title).some(number => number < 1900 && nextNumbers.includes(number + 1)) &&
    parts(title).some(part => parts(next).includes(part))
}

/**
 * @param {object} video
 * @param {Profile} profile
 * @param {ReturnType<Profile['context']>} context
 * @param {object} [current] the playing video, for Up Next
 */
export function extractFeatures(video, profile, context, current) {
  const { now } = context
  const { corpus } = profile
  const features = new Float32Array(FEATURES.length)
  const vector = corpus.vector(video)

  let interest = null
  let similarity = 0
  let timeFit = 0
  for (const entry of context.interests) {
    const score = dot(entry.interest.unit, vector) * entry.strength
    if (score > similarity) { similarity = score; interest = entry.interest; timeFit = entry.timeFit }
  }
  let dislike = 0
  for (const entry of context.dislikes) dislike = Math.max(dislike, dot(entry.interest.unit, vector) * entry.strength)
  let search = null
  let searchScore = 0
  for (const entry of context.searches) {
    const score = dot(entry.search.unit, vector) * entry.strength
    if (score > searchScore) { searchScore = score; search = entry.search }
  }
  let seed = null
  let strongestSeed = 0
  let relatedScore = 0
  const relatedSeeds = corpus.relatedSeeds(video)
  for (const entry of relatedSeeds) {
    const source = profile.videos.get(entry.seed)
    if (!(source?.reward > 0)) continue
    // Favorites and old likes keep some of their weight
    const score = Math.min(1.5, source.reward) * Math.max(0.25, decay(now - source.at, 14 * DAY)) * (1 - entry.rank / 40)
    relatedScore += score
    if (score > strongestSeed) { strongestSeed = score; seed = source.video }
  }

  features[FEATURE.bias] = 1
  // Similar videos rarely exceed 0.7
  features[FEATURE.interest] = clamp(similarity * 1.5)
  features[FEATURE.session] = clamp(dot(profile.session.unit, vector) * 1.5, -1) * context.sessionStrength
  features[FEATURE.search] = clamp(searchScore * 1.5)
  // A video can resemble a rejected and a loved one at once; the difference counts
  features[FEATURE.dislike] = clamp((dislike - similarity * 0.5) * 1.5)
  features[FEATURE.timeFit] = timeFit * features[FEATURE.interest]

  const channel = profile.channels.get(video.authorId)
  if (channel) {
    features[FEATURE.channel] = Math.tanh(profile.channelStrength(video.authorId, now) / 3)
    features[FEATURE.channelFinish] = channel.fractions / (channel.watches + 1)
    features[FEATURE.channelRecent] = channel.lastWatch > 0 ? decay(now - channel.lastWatch, 2 * DAY) : 0
    features[FEATURE.channelIgnored] = Math.tanh(channel.ignored * decay(now - channel.ignoredAt, IMPRESSION_HALF_LIFE) / 10)
  }
  features[FEATURE.subscribed] = profile.subscriptions.has(video.authorId) ? 1 : 0
  features[FEATURE.related] = Math.tanh(relatedScore / 1.5)
  if (current) {
    const entry = relatedSeeds.find(({ seed }) => seed === current.videoId)
    features[FEATURE.relatedToCurrent] = clamp((entry ? 0.8 - entry.rank / 40 : 0) + 0.5 * clamp(dot(corpus.vector(current), vector)))
  }
  const previous = current ?? profile.lastWatched
  if (previous && previous.videoId !== video.videoId && previous.authorId && previous.authorId === video.authorId &&
    isNextEpisode(previous.title ?? '', video.title ?? '')) features[FEATURE.nextInSeries] = 1

  const views = Number(video.viewCount) || 0
  if (Number(video.published) > 0) {
    const age = Math.max(HOUR, now - Number(video.published))
    features[FEATURE.fresh] = decay(age, 14 * DAY)
    features[FEATURE.new] = decay(age, 1.5 * DAY)
    features[FEATURE.age] = clamp(Math.log2(1 + age / (30 * DAY)) / 6)
    features[FEATURE.trending] = clamp(Math.log10(1 + views / (age / DAY)) / 6)
  }
  features[FEATURE.popular] = clamp(Math.log10(1 + views) / 8)
  const length = Number(video.lengthSeconds) || 0
  if (length > 0) {
    const distance = Math.log(length) - profile.duration.mean
    features[FEATURE.lengthFit] = Math.exp(-distance * distance / (2 * profile.duration.variance + 0.5))
    features[FEATURE.long] = clamp(Math.log2(length / 60) / 7)
  }
  const seen = profile.videos.get(video.videoId)
  if (seen) features[FEATURE.ignored] = ignoredFeature(seen.ignored * decay(now - seen.ignoredAt, IMPRESSION_HALF_LIFE))
  features[FEATURE.short] = video.isShort ? 1 : 0
  features[FEATURE.music] = video.isMusic ? 1 : 0
  return { features, interest, similarity, search, seed }
}

export const ignoredFeature = count => Math.tanh(count / 3)

export class Ranker {
  #weights = Object.fromEntries(HEADS.map(head => [head, Float32Array.from(FEATURES, name => PRIORS[head][name] ?? 0)]))

  #output(head, features) {
    const weights = this.#weights[head]
    let sum = 0
    for (let i = 0; i < features.length; i++) sum += weights[i] * features[i]
    return sum
  }

  /**
   * Yields regularly for a cooperative run.
   * @param {{ features: Float32Array, weight: number, labels: Record<string, [label: number, weight: number]> }[]} examples
   */
  * train(examples) {
    // With few examples, the weights stay close to what they started from
    const pull = Math.min(0.05, 0.1 / Math.max(1, examples.length))
    for (const head of HEADS) {
      const weights = this.#weights[head]
      const priors = Float32Array.from(weights)
      const squares = new Float32Array(weights.length).fill(1)
      for (let epoch = 0; epoch < EPOCHS; epoch++) {
        // In order, so that recent behavior has the last word
        for (const [index, { features, weight, labels }] of examples.entries()) {
          if (index % 500 === 499) yield
          const target = labels[head]
          if (!target) continue
          const error = (target[0] - sigmoid(this.#output(head, features))) * Math.min(5, target[1] * weight)
          for (let i = 0; i < weights.length; i++) {
            const gradient = error * features[i]
            squares[i] += gradient * gradient
            weights[i] += LEARNING_RATE * gradient / Math.sqrt(squares[i]) - pull * (weights[i] - priors[i])
          }
        }
        yield
      }
    }
  }

  /**
   * One number out of all predictions. Watch time leads, but a video that is
   * likely to disappoint loses most of it, so clickbait doesn't win.
   */
  score(features) {
    const predict = head => sigmoid(this.#output(head, features))
    return predict('click') ** 0.3 *
      Math.exp(clamp(this.#output('watch', features), -8, 4)) ** 0.7 *
      (0.5 + predict('finish')) *
      (0.4 + 1.2 * predict('satisfied')) *
      (1 - predict('rejected')) ** 2
  }
}

/**
 * Teaches the profile every event in order and returns what the ranker can
 * learn from them. Yields after each event.
 * @param {LearningEvent[]} events sorted by time
 * @param {Profile} profile
 * @param {number} now
 */
export function * replayEvents(events, profile, now) {
  const examples = []
  let context = null
  for (const event of events) {
    yield
    if (event.type === 'impression' || (event.type === 'watch' && !event.inferred)) {
      // The cards of a page are seen together, so they share a context
      if (!context || event.at - context.now > 60_000) context = profile.context(event.at)
      examples.push({
        features: extractFeatures(event.video, profile, context).features,
        labels: event.type === 'impression' ? impressionLabels(event) : watchLabels(event),
        weight: decay(now - event.at, EXAMPLE_HALF_LIFE),
      })
      // Videos get clicked for being on top, not only for being good. Learning
      // that effect as its own weight, which ranking leaves out, keeps it from
      // passing for taste. This is the "shallow tower" of YouTube's 2019 paper.
      if (event.type === 'impression') examples.at(-1).features[FEATURE.position] = clamp(Math.log2(1 + (event.position ?? 0)) / 6)
    }
    profile.apply(event)
    if (event.type !== 'impression') context = null
  }
  return examples
}

function opinionAfter({ at, record }) {
  return record.feedbackAt >= at && record.feedbackAt - at < 7 * DAY ? record.feedback : undefined
}

function impressionLabels(event) {
  const { at, record } = event
  const isResult = time => time >= at && time - at < ATTRIBUTION_WINDOW
  const seconds = Object.values(record.sessions ?? {})
    .reduce((sum, session) => isResult(session.at - session.seconds * 1000) ? sum + session.seconds : sum, 0)
  if (seconds === 0 && !isResult(record.clickedAt)) {
    const rejected = ['dismiss', 'blockChannel'].includes(opinionAfter(event))
    return { click: [0, 1], watch: [0, 1], rejected: [rejected ? 1 : 0, rejected ? 3 : 0.3] }
  }
  // As odds: opening a video and leaving it is hardly better than not opening it
  const value = Math.log2(1 + seconds / 60)
  return { click: [1, 1], watch: [value / (value + 1), value + 1] }
}

function watchLabels(event) {
  const opinion = opinionAfter(event)
  const rejected = opinion === 'dismiss' || opinion === 'blockChannel'
  const reward = watchReward(event)
  return {
    finish: [clamp(event.seconds / (event.video.lengthSeconds || 600)), 1],
    satisfied: rejected ? [0, 3] : opinion === 'positive' ? [1, 3] : [clamp(reward), 0.5],
    rejected: [rejected || reward < 0 ? 1 : 0, rejected ? 3 : 1],
  }
}
