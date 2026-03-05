import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./app/**/*.{js,ts,jsx,tsx}', './components/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        slateblue: '#1f2a44',
        mint: '#6ee7b7'
      }
    }
  },
  plugins: []
};

export default config;
