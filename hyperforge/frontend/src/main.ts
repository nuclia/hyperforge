import { createApp } from 'vue'
import { createPinia } from 'pinia'
import { createRouter, createWebHashHistory } from 'vue-router'
import App from './App.vue'
import ConfigurationEditorPage from './pages/ConfigurationEditorPage.vue'
import DriversPage from './pages/DriversPage.vue'
import ServersPage from './pages/ServersPage.vue'
import ProceduralPage from './pages/ProceduralPage.vue'
import ChatPage from './pages/ChatPage.vue'
import MemoryPage from './pages/MemoryPage.vue'

const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: '/', component: ConfigurationEditorPage },
    { path: '/drivers', component: DriversPage },
    { path: '/servers', component: ServersPage },
    { path: '/procedural', component: ProceduralPage },
    { path: '/chat', component: ChatPage },
    { path: '/memory', component: MemoryPage },
    { path: '/sources', redirect: '/drivers' },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
})

const app = createApp(App)
app.use(createPinia())
app.use(router)
app.mount('#app')
