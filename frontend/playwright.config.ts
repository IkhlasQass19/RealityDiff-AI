import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  workers: 1,
  timeout: 60000,
  use: {
    baseURL: 'http://127.0.0.1:18131',
    viewport: { width: 1440, height: 1000 },
    launchOptions: {
      executablePath: process.env.RD_CHROMIUM_EXECUTABLE,
    },
  },
  webServer: {
    command: 'python tests/serve.py',
    url: 'http://127.0.0.1:18131/api/health',
    reuseExistingServer: false,
  },
});
