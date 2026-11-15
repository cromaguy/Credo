/**
 * Maps raw backend content_type strings to user-friendly, professional genre labels.
 */
export function formatReportedGenre(contentType?: string | null, isEntertainment?: boolean): string {
  if (!contentType) {
    return isEntertainment ? 'Entertainment' : 'Factual Claim';
  }

  const raw = contentType.toLowerCase().trim();

  const GENRE_MAP: Record<string, string> = {
    animation_entertainment: 'Animation',
    standup_entertainment: 'Standup',
    comedy_entertainment: 'Comedy / Sketch',
    film_entertainment: 'Film / Movie',
    music_entertainment: 'Music',
    gaming_entertainment: 'Gaming',
    satire_or_parody: 'Satire / Parody',
    dance_performance: 'Dance',
    sports_entertainment: 'Sports',
    educational_content: 'Education',
    podcast_interview: 'Podcast',
    vlog: 'Vlog',
    tech_review: 'Tech Review',
    reaction_video: 'Reaction',
    commentary: 'Commentary',
    diy_tutorial: 'DIY / Tutorial',
    fitness_content: 'Fitness',
    food_content: 'Food & Cooking',
    fashion_beauty: 'Fashion',
    trailer: 'Trailer',
    advertisement: 'Commercial',
    malicious_deception: 'Deception',
    factual_news_or_claim: 'News / Claim',
    general_video: 'General Video',
  };

  if (GENRE_MAP[raw]) {
    return GENRE_MAP[raw];
  }

  return raw
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * Returns a concise badge string for the Claim & Intent inspector tab.
 */
export function getClaimGenreBadge(
  contentType?: string | null,
  isEntertainment?: boolean,
  veracityLabel?: string | null
): string {
  const genre = formatReportedGenre(contentType, isEntertainment);

  // If it's a creative format, display the genre directly (Animation, Comedy, Movie, etc.)
  if (isEntertainment) {
    return genre;
  }

  // If veracity is explicitly Refuted, show Refuted; otherwise show the genre
  if (veracityLabel === 'Refuted') {
    return 'Refuted';
  }

  return genre;
}
