import type { PlatformSource } from '../types/credo';

export interface PlatformMeta {
  id: PlatformSource | 'direct' | 'local';
  name: string;
  badgeLabel: string;
  color: string;
  accentBg: string;
  borderColor: string;
  glowColor: string;
}

export function detectPlatform(urlOrPath: string): {
  platform: PlatformSource | 'direct' | 'local';
  meta: PlatformMeta;
} {
  const clean = (urlOrPath || '').trim().toLowerCase();

  if (!clean) {
    return {
      platform: 'unknown',
      meta: {
        id: 'unknown',
        name: 'Unknown',
        badgeLabel: 'Media Stream',
        color: '#94A3B8',
        accentBg: 'rgba(148, 163, 184, 0.1)',
        borderColor: 'rgba(148, 163, 184, 0.3)',
        glowColor: 'rgba(148, 163, 184, 0.2)',
      },
    };
  }

  if (
    clean.startsWith('/') ||
    clean.startsWith('\\') ||
    /^[a-z]:[\\/]/i.test(clean) ||
    clean.endsWith('.mp4') ||
    clean.endsWith('.webm') ||
    clean.endsWith('.mov') ||
    clean.endsWith('.mkv') ||
    clean.includes('data/content_lake') ||
    clean.includes('data\\content_lake')
  ) {
    if (!clean.startsWith('http://') && !clean.startsWith('https://')) {
      return {
        platform: 'local',
        meta: {
          id: 'local',
          name: 'Local Media',
          badgeLabel: 'Local File',
          color: '#A855F7',
          accentBg: 'rgba(168, 85, 247, 0.12)',
          borderColor: 'rgba(168, 85, 247, 0.4)',
          glowColor: 'rgba(168, 85, 247, 0.25)',
        },
      };
    }
  }

  if (
    clean === 'youtube' ||
    clean.startsWith('yt_') ||
    clean.includes('youtube.com') ||
    clean.includes('youtu.be') ||
    clean.includes('youtube')
  ) {
    const isShort = clean.includes('/shorts/') || clean.includes('shorts');
    return {
      platform: 'youtube',
      meta: {
        id: 'youtube',
        name: isShort ? 'YouTube Shorts' : 'YouTube',
        badgeLabel: isShort ? 'YouTube Shorts' : 'YouTube Video',
        color: '#FF0000',
        accentBg: 'rgba(255, 0, 0, 0.12)',
        borderColor: 'rgba(255, 0, 0, 0.35)',
        glowColor: 'rgba(255, 0, 0, 0.25)',
      },
    };
  }

  if (
    clean === 'instagram' ||
    clean.startsWith('ig_') ||
    clean.includes('instagram.com') ||
    clean.includes('instagram')
  ) {
    const isReel = clean.includes('/reel/') || clean.includes('/reels/');
    return {
      platform: 'instagram',
      meta: {
        id: 'instagram',
        name: isReel ? 'Instagram Reel' : 'Instagram',
        badgeLabel: isReel ? 'Instagram Reel' : 'Instagram Post',
        color: '#E1306C',
        accentBg: 'rgba(225, 48, 108, 0.12)',
        borderColor: 'rgba(225, 48, 108, 0.35)',
        glowColor: 'rgba(225, 48, 108, 0.25)',
      },
    };
  }

  if (
    clean === 'tiktok' ||
    clean.startsWith('tt_') ||
    clean.includes('tiktok.com') ||
    clean.includes('tiktok')
  ) {
    return {
      platform: 'tiktok',
      meta: {
        id: 'tiktok',
        name: 'TikTok',
        badgeLabel: 'TikTok Video',
        color: '#00F2FE',
        accentBg: 'rgba(0, 242, 254, 0.12)',
        borderColor: 'rgba(0, 242, 254, 0.35)',
        glowColor: 'rgba(254, 44, 85, 0.25)',
      },
    };
  }

  if (
    clean === 'x' ||
    clean === 'twitter' ||
    clean.startsWith('x_') ||
    clean.includes('twitter.com') ||
    clean.includes('x.com')
  ) {
    return {
      platform: 'x',
      meta: {
        id: 'x',
        name: 'X (Twitter)',
        badgeLabel: 'X Post Video',
        color: '#FFFFFF',
        accentBg: 'rgba(255, 255, 255, 0.1)',
        borderColor: 'rgba(255, 255, 255, 0.25)',
        glowColor: 'rgba(255, 255, 255, 0.15)',
      },
    };
  }

  if (clean === 'local' || clean.startsWith('upload')) {
    return {
      platform: 'local',
      meta: {
        id: 'local',
        name: 'Local Media',
        badgeLabel: 'Local File',
        color: '#A855F7',
        accentBg: 'rgba(168, 85, 247, 0.12)',
        borderColor: 'rgba(168, 85, 247, 0.4)',
        glowColor: 'rgba(168, 85, 247, 0.25)',
      },
    };
  }

  if (clean.startsWith('http://') || clean.startsWith('https://')) {
    return {
      platform: 'direct',
      meta: {
        id: 'direct',
        name: 'Direct Stream',
        badgeLabel: 'Web Video Stream',
        color: '#38BDF8',
        accentBg: 'rgba(56, 189, 248, 0.12)',
        borderColor: 'rgba(56, 189, 248, 0.35)',
        glowColor: 'rgba(56, 189, 248, 0.2)',
      },
    };
  }

  return {
    platform: 'unknown',
    meta: {
      id: 'unknown',
      name: 'Unknown Platform',
      badgeLabel: 'Media Source',
      color: '#94A3B8',
      accentBg: 'rgba(148, 163, 184, 0.1)',
      borderColor: 'rgba(148, 163, 184, 0.3)',
      glowColor: 'rgba(148, 163, 184, 0.15)',
    },
  };
}
