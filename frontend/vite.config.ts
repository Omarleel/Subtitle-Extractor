import {defineConfig} from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
const target=process.env.SUBEXTRACT_BACKEND_URL||'http://127.0.0.1:8001';
export default defineConfig({plugins:[react(),tailwindcss()],server:{proxy:{'/api':target}},preview:{proxy:{'/api':target}}});
