import React from 'react';

interface LogoProps {
  className?: string;
  size?: number;
}

export const OllamaLogo: React.FC<LogoProps> = ({ className = 'w-7 h-7', size }) => (
  <svg
    viewBox="0 0 100 100"
    fill="currentColor"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    style={size ? { width: size, height: size } : undefined}
    aria-label="Ollama logo"
  >
    <path
      d="M50 10 C38 10 32 18 32 28 C32 34 35 39 37 43 C33 46 28 52 28 60 C28 68 34 76 42 78 C42 84 40 88 38 90 C44 90 50 86 52 80 C54 80 56 80 58 80 C60 86 66 90 72 90 C70 88 68 84 68 78 C76 76 82 68 82 60 C82 52 77 46 73 43 C75 39 78 34 78 28 C78 18 72 10 60 10 C57 10 54 11 50 13 C46 11 43 10 50 10 Z"
      fillRule="evenodd"
      clipRule="evenodd"
    />
    <circle cx="44" cy="30" r="3.5" fill="var(--bg-surface, #1e1e24)" />
    <circle cx="66" cy="30" r="3.5" fill="var(--bg-surface, #1e1e24)" />
    <ellipse cx="55" cy="40" rx="4" ry="2.5" fill="var(--bg-surface, #1e1e24)" />
  </svg>
);

export const HuggingFaceLogo: React.FC<LogoProps> = ({ className = 'w-7 h-7', size }) => (
  <svg
    viewBox="0 0 120 120"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    style={size ? { width: size, height: size } : undefined}
    aria-label="Hugging Face logo"
  >
    <circle cx="60" cy="58" r="46" fill="#FFD21E" />
    <circle cx="33" cy="62" r="8" fill="#FFA500" opacity="0.65" />
    <circle cx="87" cy="62" r="8" fill="#FFA500" opacity="0.65" />
    <ellipse cx="44" cy="48" rx="5" ry="6" fill="#1F2328" />
    <circle cx="46" cy="46" r="2" fill="#FFFFFF" />
    <ellipse cx="76" cy="48" rx="5" ry="6" fill="#1F2328" />
    <circle cx="78" cy="46" r="2" fill="#FFFFFF" />
    <path
      d="M44 68 C44 68 51 80 60 80 C69 80 76 68 76 68"
      stroke="#1F2328"
      strokeWidth="5"
      strokeLinecap="round"
      strokeLinejoin="round"
      fill="none"
    />
    <path
      d="M14 66 C14 58 24 54 28 62 C30 66 30 74 24 78 C20 80 14 74 14 66 Z"
      fill="#FFA500"
      stroke="#1F2328"
      strokeWidth="2.5"
    />
    <path d="M20 62 C22 64 24 67 24 70" stroke="#1F2328" strokeWidth="2" strokeLinecap="round" />
    <path
      d="M106 66 C106 58 96 54 92 62 C90 66 90 74 96 78 C100 80 106 74 106 66 Z"
      fill="#FFA500"
      stroke="#1F2328"
      strokeWidth="2.5"
    />
    <path d="M100 62 C98 64 96 67 96 70" stroke="#1F2328" strokeWidth="2" strokeLinecap="round" />
  </svg>
);
