import { runCooperatively } from './cooperativeTask.js'
import { isExternalMediaHistoryId } from './externalMediaHistory.js'
import { Corpus, dot, recommendationTerms, recommendationTokens } from './recommendations/text.js'
import { DAY, decay, IMPRESSION_HALF_LIFE, Profile } from './recommendations/profile.js'
import { extractFeatures, FEATURE, ignoredFeature, Ranker, replayEvents } from './recommendations/ranker.js'

// Older impressions say little, and learning from them takes the most time
const MAX_IMPRESSIONS = 12_000
// Old favorites and saves keep the strength they have at this age
const LASTING_AGE = 60 * DAY

function number(value) {
  return (typeof value === 'number' || typeof value === 'string') && Number.isFinite(Number(value))
    ? Math.max(0, Number(value))
    : 0
}
function id(value) { return typeof value === 'string' && value !== 'N/A' ? value.trim() : '' }
// Recommendations come from YouTube, so media from other sites in the history teaches nothing.
function valid(video) {
  return video && typeof video === 'object' && id(video.videoId) && !isExternalMediaHistoryId(video.videoId) &&
    (video.type === undefined || video.type === 'video')
}
function tie(a, b) { return a < b ? -1 : a > b ? 1 : 0 }
// Mulberry32: a feed's round reproduces its sample when the feed is reranked.
function seededRandom(seed) {
  let state = Math.floor(number(seed)) >>> 0
  return () => {
    state = (state + 0x6D2B79F5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t)
    return (((t ^ (t >>> 14)) >>> 0) + 1) / 4294967297
  }
}
// Gumbel noise turns an argmax over log weights into sampling proportional to weight.
function gumbel(random) { return -Math.log(-Math.log(random())) }
function sampleOrder(items, weight, random) {
  return items.map(item => ({ item, key: Math.log(weight(item)) + gumbel(random) }))
    .sort((a, b) => b.key - a.key).map(({ item }) => item)
}

export function recommendationSubscriptionIds(subscriptions) {
  return (Array.isArray(subscriptions) ? subscriptions : [])
    .map(channel => typeof channel === 'string' ? channel : channel?.id)
    .filter(channel => typeof channel === 'string' && channel.length > 0)
}

/** Select only the learning budget; history is already sorted by recency. */
export function getRecommendationLearningEntries(videos, isVisible, limit = 1000) {
  const recent = []
  for (const video of videos) {
    if (!valid(video) || !isVisible(video)) continue
    recent.push(video)
    if (recent.length >= limit) break
  }
  return recent
}

/**
 * Turns everything that the app remembers into one list of events.
 * Actual playback observations replace seekable resume positions when available.
 */
function * collectEventSteps(history, { now, evidence, favorites, saved, searches, corpus }) {
  const events = []
  const impressions = []
  const past = at => Math.min(now, number(at))

  /** @type {Map<string, object>} */
  const videos = new Map()
  const merge = video => {
    const known = videos.get(video.videoId)
    const merged = { ...known, ...Object.fromEntries(Object.entries(video).filter(([, value]) => value != null && value !== '')) }
    videos.set(video.videoId, merged)
  }
  const watched = []
  for (const record of history.toSorted((a, b) => number(b.timeWatched) - number(a.timeWatched)).slice(0, 1000)) {
    yield
    if (videos.has(record.videoId)) continue
    merge(record)
    if (!evidence.get(record.videoId)?.sessions) watched.push(record)
  }
  const lasting = []
  for (const [list, type] of [[saved, 'save'], [favorites, 'favorite']]) {
    let count = 0
    for (const video of (Array.isArray(list) ? list : [])) {
      yield
      if (!valid(video)) continue
      if (!videos.has(video.videoId)) merge(video)
      lasting.push({ type, at: Math.max(now - LASTING_AGE, past(video.timeAdded)), id: video.videoId })
      if (++count >= 500) break
    }
  }
  for (const record of evidence.values()) {
    yield
    merge(record)
  }
  for (const video of videos.values()) {
    yield
    corpus.add(video)
  }

  for (const record of watched) {
    const length = number(record.lengthSeconds)
    const seconds = record.isWatched === true ? length || 600 : number(record.watchProgress)
    events.push({ type: 'watch', at: past(record.timeWatched), video: videos.get(record.videoId), seconds, inferred: true })
  }
  for (const { type, at, id } of lasting) events.push({ type, at, video: videos.get(id) })
  for (const record of evidence.values()) {
    yield
    const video = videos.get(record.videoId)
    for (const [index, at] of (record.impressions ?? []).entries()) {
      impressions.push({ type: 'impression', at, video, record, position: record.positions?.[index] })
    }
    if (record.clickedAt) events.push({ type: 'click', at: record.clickedAt, video })
    for (const { seconds, at, auto } of Object.values(record.sessions ?? {})) {
      events.push({ type: 'watch', at, video, record, seconds, auto })
    }
    if (record.feedback) events.push({ type: record.feedback, at: past(record.feedbackAt), video })
  }
  for (const { query, at } of searches) {
    yield
    if (typeof query === 'string' && query) events.push({ type: 'search', at: past(at), query })
  }
  impressions.sort((a, b) => b.at - a.at)
  return [...events, ...impressions.slice(0, MAX_IMPRESSIONS)].sort((a, b) => a.at - b.at)
}

/**
 * Learns separate interests, the current session, channels, dislikes, and how
 * this viewer reacts to recommendations. Saved videos and positive feedback
 * contribute even before the first watch.
 */
function * buildRecommendationProfileSteps(history, {
  now = Date.now(), records = [], favorites = [], saved = [], subscriptions = [], searches = [], round = 0,
} = {}) {
  const entries = []
  const seenVideoIds = new Set()
  for (const video of (Array.isArray(history) ? history : [])) {
    if (valid(video)) entries.push(video)
    const videoId = id(video?.videoId)
    if (videoId) seenVideoIds.add(videoId)
    yield
  }
  const evidence = new Map()
  for (const record of (Array.isArray(records) ? records : [])) {
    if (valid(record)) evidence.set(record.videoId, record)
    yield
  }
  const blockedChannels = new Set()
  const rejectedIds = new Set()
  for (const record of evidence.values()) {
    if (record.feedback === 'blockChannel' && record.authorId) blockedChannels.add(record.authorId)
    if (['dismiss', 'blockChannel'].includes(record.feedback)) rejectedIds.add(record.videoId)
    yield
  }

  const corpus = new Corpus()
  const taste = new Profile(corpus, recommendationSubscriptionIds(subscriptions))
  const events = yield * collectEventSteps(entries, { now, evidence, favorites, saved, searches, corpus })
  const examples = yield * replayEvents(events, taste, now)
  const ranker = new Ranker()
  yield * ranker.train(examples)

  const lastingIds = new Set(events.filter(event => event.type === 'save' || event.type === 'favorite').map(event => event.video.videoId))
  const enjoyed = [...taste.videos.values()]
    .filter(({ video, reward }) => reward > 0 && !rejectedIds.has(video.videoId) && !blockedChannels.has(video.authorId))
    .map(({ video, reward, at }) => ({
      video,
      reward,
      score: reward * Math.max(lastingIds.has(video.videoId) ? 0.25 : 0, decay(now - at, 60 * DAY)),
    }))
    .sort((a, b) => tie(a.video.videoId, b.video.videoId))

  // Each round samples the whole learning budget in proportion to its weight,
  // so recent interests lead without a top-N window repeating the same seeds.
  const random = seededRandom(round)
  // MMR seed selection covers different interests before repeating one topic.
  const seeds = []
  const seedPool = enjoyed.filter(source => source.reward >= 0.4)
    .map(source => ({ source, key: Math.log(source.score) + gumbel(random) }))
  while (seeds.length < 4 && seedPool.length) {
    let bestIndex = 0
    let bestScore = -Infinity
    for (let i = 0; i < seedPool.length; i++) {
      const { source, key } = seedPool[i]
      const vector = corpus.vector(source.video)
      const similarity = Math.max(0, ...seeds.map(seed => dot(corpus.vector(seed.video), vector)))
      const channelCount = seeds.filter(seed => seed.video.authorId === source.video.authorId).length
      const score = key + Math.log((1 - Math.min(1, similarity) * 0.8) / (1 + channelCount * 2))
      if (score > bestScore) { bestScore = score; bestIndex = i }
    }
    seeds.push(seedPool.splice(bestIndex, 1)[0].source)
    yield
  }

  const channelWeights = new Map([...taste.channels.keys()]
    .map(channel => [channel, Math.tanh(taste.channelStrength(channel, now) / 3)])
    .filter(([channel, weight]) => weight > 0 && !blockedChannels.has(channel))
    .sort((a, b) => tie(a[0], b[0])))
  const channels = sampleOrder([...channelWeights], ([, weight]) => weight, random)
    .slice(0, 3).map(([channel]) => channel)

  // The strongest words of sampled interests, without repeating one
  const queries = []
  for (const { interest } of sampleOrder(taste.rankedInterests(now), ({ strength }) => strength, random)) {
    const words = taste.interestWords(interest, 2)
    if (words.length < 2 || queries.some(query => words.some(word => query.includes(word)))) continue
    queries.push(words)
    if (queries.length === 3) break
  }

  return {
    channels,
    queries: queries.map(words => words.join(' ')),
    seeds: seeds.map(({ video }) => ({ videoId: video.videoId, title: video.title, authorId: video.authorId })),
    channelWeights,
    seenVideoIds,
    evidence,
    rejectedIds,
    blockedChannels,
    subscriptions: taste.subscriptions,
    hasInterests: taste.interests.length > 0,
    taste,
    ranker,
    round,
  }
}

/** Impressions since the last click, older ones counting less */
function ignoredCount(record, now) {
  return (record?.impressions ?? []).filter(at => at > (record.clickedAt ?? 0))
    .reduce((sum, at) => sum + decay(now - at, IMPRESSION_HALF_LIFE), 0)
}

/** Predict how each video would do, and say why it may interest the viewer. */
function * scoreRecommendationCandidateSteps(candidates, profile, { exploration = 0.2, now = Date.now() } = {}) {
  const { taste, ranker } = profile
  const context = taste.context(now)
  const scored = new Map()
  for (const video of (Array.isArray(candidates) ? candidates : [])) {
    yield
    if (!valid(video) || profile.seenVideoIds.has(video.videoId) || profile.rejectedIds.has(video.videoId) || profile.blockedChannels.has(video.authorId)) continue
    const subscribed = profile.subscriptions.has(video.authorId)
    if (!profile.hasInterests && !subscribed) continue
    const extracted = extractFeatures(video, taste, context)
    const { features } = extracted
    // Searches and channels also return videos that have nothing to do with the
    // viewer. YouTube relating one to a watched video is reason enough to try it.
    if (!subscribed && features[FEATURE.channel] <= 0 && taste.corpus.relatedSeeds(video).length === 0 &&
      !sharesKnownWord(video, taste)) continue
    const record = profile.evidence.get(video.videoId)
    // The evidence can leave out the impression of the feed on screen
    features[FEATURE.ignored] = ignoredFeature(ignoredCount(record, now))
    const recentlyShown = record?.impressions?.at(-1) > now - 30 * 60_000
    const familiar = features[FEATURE.channel] > 0 || subscribed
    const uncertainty = familiar ? 0 : 1 / Math.sqrt(1 + (record?.impressions?.length ?? 0))
    const score = ranker.score(features) * (recentlyShown ? 0.25 : 1) * (1 + Math.min(0.5, exploration) * uncertainty)
    scored.set(video.videoId, {
      video,
      score,
      vector: taste.corpus.vector(video),
      reason: recommendationReason(video, extracted, profile),
      discovery: !familiar,
      unfamiliar: !familiar && extracted.similarity < 0.35 && features[FEATURE.dislike] < 0.2 && !record?.impressions?.length,
    })
  }
  return [...scored.values()].sort((a, b) => b.score - a.score || tie(a.video.videoId, b.video.videoId))
}

// Vectors of unrelated videos can look slightly similar by chance, unlike their words
function sharesKnownWord(video, taste) {
  return [...recommendationTerms(video)].some(([word, weight]) => weight >= 0.5 && (
    taste.interests.some(interest => interest.words.has(word)) ||
    taste.searches.some(({ words }) => words.has(word))))
}

function recommendationReason(video, { features, interest, similarity, search, seed }, { taste, hasInterests }) {
  if (features[FEATURE.nextInSeries]) return { type: 'channel', text: video.author ?? '' }
  const source = (video.recommendationSources ?? [])[0]
  const topic = interest && taste.interestWords(interest, 1)[0]
  const options = [
    { type: 'related', text: seed?.title, strength: features[FEATURE.related] * 1.2 },
    { type: 'channel', text: video.author, strength: features[FEATURE.channel] * 1.2 },
    { type: 'topic', text: search?.query, strength: features[FEATURE.search] * 0.9 },
    // The word has to be in the title, as an unrelated one would look like a mistake
    { type: 'topic', text: recommendationTokens(video.title).includes(topic) ? topic : '', strength: similarity * 1.5 },
    { type: 'subscription', text: video.author, strength: features[FEATURE.subscribed] * (hasInterests ? 0.3 : 2) },
    // What found the video explains it when nothing else does
    { type: 'related', text: source?.type === 'related' ? taste.videos.get(source.id)?.video.title : '', strength: 0.1 },
    { type: 'channel', text: source?.type === 'channel' ? video.author : '', strength: 0.1 },
    { type: 'topic', text: source?.type === 'search' ? source.id : topic, strength: 0.05 },
  ].filter(option => option.text)
  const best = options.reduce((best, option) => option.strength > best.strength ? option : best, { type: 'topic', text: '', strength: 0 })
  return { type: best.type, text: best.text }
}

/** Equal titles with enough words are taken for the same video uploaded twice. */
function titleKey(video) {
  const words = [...new Set(recommendationTokens(video.title))]
  return words.length > 2 ? words.sort().join(' ') : null
}

// Kept items are already shown; they count toward the limit and diversity but are not returned.
function * diversifyRecommendationSteps(scored, profile, { limit = 24, exploration = 0.2, kept = [] } = {}) {
  limit = Math.floor(number(limit))
  const random = seededRandom(number(profile.round) + kept.length)
  const keptIds = new Set(kept.map(video => video.videoId))
  const pool = scored.filter(item => !keptIds.has(item.video.videoId))
  const unfamiliar = pool.filter(item => item.unfamiliar)
  const penalties = new Float64Array(pool.length).fill(1)
  const used = new Set()
  const titles = new Set()
  const channelCounts = new Map()
  // Three cards per channel and page of 24 keep each page varied without
  // running a longer feed dry once the sources' channels filled the first page.
  const channelCap = 3 * Math.max(1, Math.ceil(limit / 24))

  function * place(video) {
    const channel = id(video.authorId)
    channelCounts.set(channel, (channelCounts.get(channel) ?? 0) + 1)
    titles.add(titleKey(video))
    const vector = profile.taste.corpus.vector(video)
    for (let i = 0; i < pool.length; i++) {
      const similarity = dot(pool[i].vector, vector)
      if (similarity > 0.25) penalties[i] *= 1 - 0.35 * similarity
      if (id(pool[i].video.authorId) === channel) penalties[i] *= 0.6
      // Yielding every few candidates lets a cooperative run pause within a pass.
      if (i % 64 === 63) yield
    }
  }
  function fits(item) {
    return !used.has(item) && (channelCounts.get(id(item.video.authorId)) ?? 0) < channelCap &&
      !(titleKey(item.video) !== null && titles.has(titleKey(item.video)))
  }

  for (const video of kept) yield * place(video)
  const selected = []
  while (kept.length + selected.length < limit) {
    yield
    let picked = null
    // Now and then something unlike the rest, better ones being more likely.
    // How that goes is how new interests are found.
    if (selected.length > 1 && random() < Math.min(0.5, exploration) / 2) {
      const options = unfamiliar.filter(fits).slice(0, 40)
      picked = options[Math.floor(random() * random() * options.length)]
    }
    if (!picked) {
      let bestScore = -Infinity
      for (let i = 0; i < pool.length; i++) {
        const score = pool[i].score * penalties[i]
        if (score > bestScore && fits(pool[i])) { bestScore = score; picked = pool[i] }
      }
    }
    if (!picked) break
    used.add(picked)
    selected.push(picked)
    yield * place(picked.video)
  }
  return selected
}

export function buildRecommendationProfileAsync(history, options, isCancelled) {
  return runCooperatively(buildRecommendationProfileSteps(history, options), isCancelled)
}

export async function rankRecommendationCandidatesAsync(candidates, profile, options, isCancelled) {
  const scored = await runCooperatively(scoreRecommendationCandidateSteps(candidates, profile, options), isCancelled)
  return scored && runCooperatively(diversifyRecommendationSteps(scored, profile, options), isCancelled)
}

/**
 * Orders YouTube's list for the playing video by how well each fits the viewer.
 * @param {object[]} videos in YouTube's order
 * @param {object} current the playing video
 * @returns {object[]}
 */
export function rankUpNext(videos, current, profile, now = Date.now()) {
  const { taste, ranker } = profile
  const context = taste.context(now)
  const pool = videos.map((video, rank) => {
    const listed = { ...video, recommendationSources: [{ type: 'related', id: current.videoId, rank: Math.min(rank, 20) }] }
    const unwanted = profile.rejectedIds.has(video.videoId) || profile.blockedChannels.has(video.authorId)
    return {
      video,
      score: unwanted || !valid(video) ? 0 : ranker.score(extractFeatures(listed, taste, context, current).features),
    }
  })
  const sorted = []
  while (pool.length > 0) {
    let best = 0
    for (let i = 1; i < pool.length; i++) if (pool[i].score > pool[best].score) best = i
    const [{ video }] = pool.splice(best, 1)
    sorted.push(video)
    for (const item of pool) if (video.authorId && item.video.authorId === video.authorId) item.score *= 0.8
  }
  return sorted
}

/** What the algorithm has learned, for the viewer to see. */
export function describeRecommendationProfile({ taste, channelWeights }, now = Date.now()) {
  return {
    interests: taste.rankedInterests(now).filter(({ strength }) => strength >= 0.02)
      .map(({ interest, strength }) => ({ words: taste.interestWords(interest, 4), strength })),
    channels: [...channelWeights].map(([channelId, strength]) => ({ id: channelId, name: taste.channels.get(channelId).name || channelId, strength }))
      .sort((a, b) => b.strength - a.strength).slice(0, 24),
  }
}
