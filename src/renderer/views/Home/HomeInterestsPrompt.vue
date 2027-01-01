<template>
  <FtPrompt
    autosize
    :label="t('Home Page.Your interests')"
    theme="interestsPrompt"
    @click="emit('close')"
  >
    <p class="interestsDescription">
      {{ t('Home Page.Your interests description') }}
    </p>
    <FtLoader v-if="learned === undefined" />
    <p v-else-if="!learned || learned.interests.length + learned.channels.length === 0">
      {{ t('Home Page.Recommendations need history') }}
    </p>
    <template v-else>
      <ul class="interests">
        <li
          v-for="interest in learned.interests"
          :key="interest.words.join()"
        >
          <span dir="auto">{{ interest.words.join(', ') }}</span>
          <span
            class="interestStrength"
            :style="{ inlineSize: `${interest.strength * 100}%` }"
          />
        </li>
      </ul>
      <template v-if="learned.channels.length > 0">
        <h3>{{ t('Channels.Channels') }}</h3>
        <ul class="interests">
          <li
            v-for="channel in learned.channels"
            :key="channel.id"
          >
            <span dir="auto">{{ channel.name }}</span>
            <span
              class="interestStrength"
              :style="{ inlineSize: `${channel.strength * 100}%` }"
            />
          </li>
        </ul>
      </template>
    </template>
    <FtButtonGroup class="interestsActions">
      <FtButton
        :label="t('Settings.Data Settings.Export')"
        :icon="['fas', 'file-export']"
        :disabled="!learned"
        @click="exportData"
      />
      <FtButton
        :label="t('Close')"
        :icon="['fas', 'xmark']"
        :background-color="null"
        :text-color="null"
        @click="emit('close')"
      />
    </FtButtonGroup>
  </FtPrompt>
</template>

<script setup>
import { onMounted, shallowRef } from 'vue'
import { useI18n } from 'vue-i18n'

import FtButton from '../../components/FtButton/FtButton.vue'
import FtButtonGroup from '../../components/FtButtonGroup/FtButtonGroup.vue'
import FtLoader from '../../components/FtLoader/FtLoader.vue'
import FtPrompt from '../../components/FtPrompt/FtPrompt.vue'

import store from '../../store/index'
import { getRecommendationProfile } from '../../composables/useHomeRecommendations'
import { describeRecommendationProfile } from '../../helpers/recommendations'
import { ERROR_TOAST_ICON, showToast, writeFileWithPicker } from '../../helpers/utils'

// What the recommendations have learned about the viewer, and a copy of everything behind it.
const emit = defineEmits(['close'])
const { t } = useI18n()

/** @type {import('vue').ShallowRef<ReturnType<typeof describeRecommendationProfile> | null | undefined>} undefined while loading */
const learned = shallowRef()

onMounted(async () => {
  try {
    const profile = await getRecommendationProfile()
    learned.value = profile && describeRecommendationProfile(profile)
  } catch (error) {
    console.error('Could not read what the recommendations learned', error)
    learned.value = null
  }
})

async function exportData() {
  try {
    await writeFileWithPicker(
      'recommendation-data.json',
      JSON.stringify({ ...learned.value, records: store.getters.getRecommendationRecords }, null, 2),
      t('Settings.Storage Settings.Recommendation Data'),
      'application/json',
      '.json',
      'recommendation-data',
      'downloads'
    )
  } catch (error) {
    console.error('Could not export the recommendation data', error)
    showToast({ message: `${t('Timestamp Notes.Export Failed')}: ${error}`, icon: ERROR_TOAST_ICON })
  }
}
</script>

<style scoped>
.interestsDescription {
  color: var(--secondary-text-color);
}

.interests {
  display: grid;
  gap: 12px;
  margin: 0;
  padding: 0;
  list-style: none;
  overflow-wrap: anywhere;
}

.interestStrength {
  display: block;
  block-size: 4px;
  min-inline-size: 4px;
  margin-block-start: 4px;
  border-radius: var(--shape-corner-extra-small);
  background: var(--primary-color);
}

.interestsActions {
  margin-block-start: 16px;
}
</style>
