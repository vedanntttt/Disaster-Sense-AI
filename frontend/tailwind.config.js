/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        disaster: {
          flood: "#3B82F6",
          earthquake: "#F59E0B",
          fire: "#EF4444",
          cyclone: "#8B5CF6",
          landslide: "#6B7280",
        },
      },
    },
  },
  plugins: [],
};
