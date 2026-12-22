<template>
  <div class="app-shell">
    <nav class="app-nav">
      <div class="brand-mark" title="Hyperforge v2 Studio">HF</div>

      <RouterLink to="/" class="nav-link" exact-active-class="nav-link--active">
        <span class="nav-icon">⬡</span>
        <span>Studio</span>
      </RouterLink>

      <RouterLink to="/drivers" class="nav-link" active-class="nav-link--active">
        <span class="nav-icon">⛁</span>
        <span>Drivers</span>
      </RouterLink>

      <RouterLink to="/servers" class="nav-link" active-class="nav-link--active">
        <span class="nav-icon">⇄</span>
        <span>Servers</span>
      </RouterLink>

      <RouterLink to="/procedural" class="nav-link" active-class="nav-link--active">
        <span class="nav-icon">◈</span>
        <span>Graphs</span>
      </RouterLink>

      <RouterLink to="/chat" class="nav-link" active-class="nav-link--active">
        <span class="nav-icon">💬</span>
        <span>Interact</span>
      </RouterLink>

      <RouterLink to="/memory" class="nav-link" active-class="nav-link--active">
        <span class="nav-icon">🧠</span>
        <span>Memory</span>
      </RouterLink>

      <div class="nav-spacer" />

      <button
        class="nav-link nav-btn"
        :class="{ 'nav-btn--warn': configurationStore.authRequired }"
        title="API v2 Connection & Authentication"
        @click="showConnModal = true"
      >
        <span class="nav-icon">⚙</span>
        <span>API</span>
      </button>
    </nav>

    <div class="app-content">
      <RouterView />
    </div>

    <ConnectionModal
      v-if="showConnModal"
      @close="showConnModal = false"
    />
  </div>
</template>

<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import { useConfigurationStore } from '@/stores/configuration'
import { useSchemaStore } from '@/stores/schema'
import ConnectionModal from '@/components/common/ConnectionModal.vue'

const configurationStore = useConfigurationStore()
const schemaStore = useSchemaStore()
const showConnModal = ref(false)

onMounted(async () => {
  await configurationStore.load()
  await schemaStore.load(configurationStore.activeAgentId || undefined)
})

watch(
  () => configurationStore.authRequired,
  (needed) => {
    if (needed) showConnModal.value = true
  },
)
</script>

<style>
*, *::before, *::after { box-sizing: border-box; }
html, body, #app {
  margin: 0; padding: 0; height: 100%;
  width: 100%; overflow: hidden;
  background: #11111d; color: #e4e4f2;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
}
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #2e2e48; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #4a4a70; }
</style>

<style scoped>
.app-shell {
  display: flex;
  flex-direction: row;
  height: 100vh;
  overflow: hidden;
}

.app-nav {
  display: flex;
  flex-direction: column;
  align-items: center;
  width: 64px;
  background: #090912;
  border-right: 1px solid #1d1d32;
  padding: 12px 0;
  gap: 6px;
  flex-shrink: 0;
  z-index: 100;
}

.brand-mark {
  width: 36px;
  height: 36px;
  border-radius: 9px;
  background: linear-gradient(135deg, #7c5cfc, #2196f3);
  color: #fff;
  font-weight: 900;
  font-size: 13px;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 6px;
  letter-spacing: 0.04em;
}

.nav-link {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  width: 50px;
  height: 46px;
  border-radius: 9px;
  text-decoration: none;
  color: #727290;
  font-size: 9.5px;
  font-weight: 600;
  gap: 3px;
  transition: background 0.15s, color 0.15s;
}

.nav-link:hover { background: #17172a; color: #cfcfe6; }
.nav-link--active { background: #1d1938; color: #b79eff; }

.nav-btn {
  background: none;
  border: 1px solid transparent;
  cursor: pointer;
}
.nav-btn--warn {
  border-color: #f5a623;
  color: #f5a623;
}

.nav-icon { font-size: 16px; line-height: 1; }
.nav-spacer { flex: 1; }

.app-content {
  flex: 1;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}
</style>
