import { useState, useEffect } from 'react';

export type ThemeMode = 'system' | 'dark' | 'light';

export type AccentId = 'sage' | 'emerald' | 'ocean' | 'violet' | 'amber' | 'rose';

/**
 * Accent palettes mirror the `[data-accent]` blocks in index.css. Each id also has a
 * `.swatch-<id>` class there that renders the palette's own colour in the active theme.
 */
export const ACCENTS: { id: AccentId; label: string }[] = [
  { id: 'emerald', label: 'Emerald' },
  { id: 'sage', label: 'Sage' },
  { id: 'ocean', label: 'Ocean' },
  { id: 'violet', label: 'Violet' },
  { id: 'amber', label: 'Amber' },
  { id: 'rose', label: 'Rose' },
];

const ACCENT_STORAGE_KEY = 'credo_accent';

const readStoredAccent = (): AccentId => {
  const saved = localStorage.getItem(ACCENT_STORAGE_KEY);
  return ACCENTS.some((accent) => accent.id === saved) ? (saved as AccentId) : 'emerald';
};

export function useTheme() {
  const [theme, setThemeState] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem('credo_theme') as ThemeMode;
    return saved === 'dark' || saved === 'light' || saved === 'system' ? saved : 'system';
  });

  const [accent, setAccentState] = useState<AccentId>(readStoredAccent);

  const [resolvedTheme, setResolvedTheme] = useState<'dark' | 'light'>('dark');

  useEffect(() => {
    const root = document.documentElement;

    const applyTheme = () => {
      let isDark = false;
      if (theme === 'system') {
        isDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
      } else {
        isDark = theme === 'dark';
      }

      setResolvedTheme(isDark ? 'dark' : 'light');
      if (isDark) {
        root.classList.add('dark');
      } else {
        root.classList.remove('dark');
      }
    };

    applyTheme();

    if (theme === 'system') {
      const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
      const listener = () => applyTheme();
      mediaQuery.addEventListener('change', listener);
      return () => mediaQuery.removeEventListener('change', listener);
    }
  }, [theme]);

  // The default palette lives in :root, so it needs no attribute of its own.
  useEffect(() => {
    const root = document.documentElement;
    if (accent === 'emerald') {
      root.removeAttribute('data-accent');
    } else {
      root.setAttribute('data-accent', accent);
    }
  }, [accent]);

  const setTheme = (newTheme: ThemeMode) => {
    setThemeState(newTheme);
    localStorage.setItem('credo_theme', newTheme);
  };

  const setAccent = (newAccent: AccentId) => {
    setAccentState(newAccent);
    localStorage.setItem(ACCENT_STORAGE_KEY, newAccent);
  };

  return { theme, resolvedTheme, setTheme, accent, setAccent };
}
