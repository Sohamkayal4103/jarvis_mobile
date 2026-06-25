import type * as SQLite from "expo-sqlite";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { ensureRunAgentTables } from "../lib/runAgent";

type CharactersScreenProps = {
  db: SQLite.SQLiteDatabase | null;
  dbReady: boolean;
  isActive: boolean;
  refreshToken: number;
  primaryUserName: string;
  primaryUserRecord: {
    displayName: string;
    embeddingLength: number;
    createdAt: string | null;
    durationSeconds: number | null;
    processingStatus: string;
  } | null;
};

type CharacterListRow = {
  id: string;
  display_name: string;
  summary: string | null;
  last_conversation_at: string | null;
  conversation_count: number | null;
  created_at: string;
  updated_at: string;
};

type PrimaryPersonRow = CharacterListRow & {
  is_primary_user: number;
};

type CountRow = {
  count: number | null;
};

type MemoryRow = {
  content: string;
  created_at: string;
  source_session_id: string;
};

type SpeakerProfileRow = {
  sample_count: number | null;
  updated_at: string;
};

type RelationshipSignal = {
  tone: string | null;
  affinity: number | null;
  topics: string[];
  createdAt: string;
  sourceSessionId: string;
};

type CharacterListItem = {
  id: string;
  displayName: string;
  summary: string | null;
  lastConversationAt: string | null;
  conversationCount: number;
  closeness: string;
  frequency: string;
  averageAffinity: number | null;
  factCount: number;
  followUpCount: number;
  topicPreview: string[];
};

type CharacterDetail = {
  id: string | null;
  displayName: string;
  summary: string | null;
  lastConversationAt: string | null;
  conversationCount: number;
  closeness: string;
  frequency: string;
  averageAffinity: number | null;
  facts: string[];
  followUps: string[];
  relationshipSignals: RelationshipSignal[];
  speakerSampleCount: number;
  speakerProfileUpdatedAt: string | null;
  createdAt: string | null;
  updatedAt: string | null;
  isPrimaryUser: boolean;
};

type ScreenView =
  | { type: "list" }
  | { type: "self" }
  | { type: "person"; personId: string };

const MAX_CHARACTERS = 25;

function formatTimestamp(value: string | null | undefined): string {
  if (!value) {
    return "Not yet";
  }

  const parsed = Date.parse(value);
  if (Number.isNaN(parsed)) {
    return "Not yet";
  }

  return new Date(parsed).toLocaleString();
}

function formatRelativeConversationCount(count: number): string {
  if (count <= 0) {
    return "No completed conversations yet";
  }
  if (count === 1) {
    return "1 completed conversation";
  }
  return `${count} completed conversations`;
}

function formatDuration(seconds: number | null | undefined): string {
  if (!seconds || seconds <= 0) {
    return "Not available";
  }

  if (seconds < 60) {
    return `${Math.round(seconds)} sec`;
  }

  const minutes = Math.floor(seconds / 60);
  const remainder = Math.round(seconds % 60);
  return `${minutes} min ${remainder} sec`;
}

function parseRelationshipSignals(rows: MemoryRow[]): RelationshipSignal[] {
  return rows.flatMap((row) => {
    try {
      const parsed = JSON.parse(row.content) as {
        tone?: string | null;
        affinity?: number | null;
        topics?: string[];
      };

      return [
        {
          tone: typeof parsed.tone === "string" ? parsed.tone.trim() || null : null,
          affinity: typeof parsed.affinity === "number" && !Number.isNaN(parsed.affinity) ? parsed.affinity : null,
          topics: Array.isArray(parsed.topics)
            ? parsed.topics.map((topic) => topic.trim()).filter((topic) => topic.length > 0)
            : [],
          createdAt: row.created_at,
          sourceSessionId: row.source_session_id,
        },
      ];
    } catch {
      return [];
    }
  });
}

function getAverageAffinity(signals: RelationshipSignal[]): number | null {
  const affinityValues = signals
    .map((signal) => signal.affinity)
    .filter((value): value is number => typeof value === "number" && !Number.isNaN(value));

  if (affinityValues.length === 0) {
    return null;
  }

  const total = affinityValues.reduce((sum, value) => sum + value, 0);
  return total / affinityValues.length;
}

function getTopicPreview(signals: RelationshipSignal[]): string[] {
  const topics = new Set<string>();
  for (const signal of signals) {
    for (const topic of signal.topics) {
      if (topics.size >= 3) {
        return Array.from(topics);
      }
      topics.add(topic);
    }
  }
  return Array.from(topics);
}

function getFrequencyLabel(conversationCount: number, isPrimaryUser = false): string {
  if (isPrimaryUser) {
    return "self";
  }

  if (conversationCount >= 10) {
    return "very often";
  }
  if (conversationCount >= 5) {
    return "often";
  }
  if (conversationCount >= 2) {
    return "sometimes";
  }
  return "almost never";
}

function getClosenessLabel(
  averageAffinity: number | null,
  conversationCount: number,
  isPrimaryUser = false
): string {
  if (isPrimaryUser) {
    return "self";
  }

  if (averageAffinity != null) {
    if (averageAffinity >= 4.25) {
      return "very close";
    }
    if (averageAffinity >= 3) {
      return "friendly";
    }
    return "not close";
  }

  if (conversationCount >= 8) {
    return "very close";
  }
  if (conversationCount >= 3) {
    return "friendly";
  }
  return "not close";
}

function getDetailTitle(view: ScreenView, primaryUserName: string): string {
  if (view.type === "self") {
    return primaryUserName === "there" ? "Self Info" : `${primaryUserName}'s Profile`;
  }
  if (view.type === "person") {
    return "Profile";
  }
  return "Characters";
}

function toUserFacingErrorMessage(error: unknown): string {
  const message = error instanceof Error ? error.message : "";

  if (
    message.includes("conversation_count") ||
    message.includes("no such column") ||
    message.includes("no such table")
  ) {
    return "Characters are still getting ready. Please try again.";
  }

  return "Could not load this page right now.";
}

export default function CharactersScreen({
  db,
  dbReady,
  isActive,
  refreshToken,
  primaryUserName,
  primaryUserRecord,
}: CharactersScreenProps) {
  const [view, setView] = useState<ScreenView>({ type: "list" });
  const [characters, setCharacters] = useState<CharacterListItem[]>([]);
  const [charactersCount, setCharactersCount] = useState(0);
  const [primaryPersonId, setPrimaryPersonId] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<CharacterDetail | null>(null);
  const [isLoadingList, setIsLoadingList] = useState(false);
  const [isLoadingDetail, setIsLoadingDetail] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const loadCharacters = useCallback(async () => {
    if (!dbReady || !db) {
      return;
    }

    setIsLoadingList(true);
    setErrorMessage(null);

    try {
      await ensureRunAgentTables(db);

      const primaryRow = await db.getFirstAsync<PrimaryPersonRow>(
        `
          SELECT
            id,
            display_name,
            summary,
            last_conversation_at,
            conversation_count,
            created_at,
            updated_at,
            is_primary_user
          FROM people
          WHERE is_primary_user = 1
          LIMIT 1
        `
      );
      setPrimaryPersonId(primaryRow?.id ?? null);

      const countRow = await db.getFirstAsync<CountRow>(
        `SELECT COUNT(*) AS count FROM people WHERE COALESCE(is_primary_user, 0) = 0`
      );
      setCharactersCount(countRow?.count ?? 0);

      const rows = await db.getAllAsync<CharacterListRow>(
        `
          SELECT
            id,
            display_name,
            summary,
            last_conversation_at,
            conversation_count,
            created_at,
            updated_at
          FROM people
          WHERE COALESCE(is_primary_user, 0) = 0
          ORDER BY
            COALESCE(last_conversation_at, '') DESC,
            COALESCE(conversation_count, 0) DESC,
            updated_at DESC
          LIMIT ?
        `,
        [MAX_CHARACTERS]
      );

      const mappedItems = await Promise.all(
        rows.map(async (row) => {
          const signalRows = await db.getAllAsync<MemoryRow>(
            `
              SELECT content, created_at, source_session_id
              FROM person_memories
              WHERE person_id = ? AND memory_type = 'relationship_signal'
              ORDER BY created_at DESC
              LIMIT 5
            `,
            [row.id]
          );
          const factCountRow = await db.getFirstAsync<CountRow>(
            `SELECT COUNT(*) AS count FROM person_memories WHERE person_id = ? AND memory_type = 'fact'`,
            [row.id]
          );
          const followUpCountRow = await db.getFirstAsync<CountRow>(
            `SELECT COUNT(*) AS count FROM person_memories WHERE person_id = ? AND memory_type = 'follow_up'`,
            [row.id]
          );

          const parsedSignals = parseRelationshipSignals(signalRows);
          const averageAffinity = getAverageAffinity(parsedSignals);
          const conversationCount = row.conversation_count ?? 0;

          return {
            id: row.id,
            displayName: row.display_name,
            summary: row.summary,
            lastConversationAt: row.last_conversation_at,
            conversationCount,
            closeness: getClosenessLabel(averageAffinity, conversationCount),
            frequency: getFrequencyLabel(conversationCount),
            averageAffinity,
            factCount: factCountRow?.count ?? 0,
            followUpCount: followUpCountRow?.count ?? 0,
            topicPreview: getTopicPreview(parsedSignals),
          } satisfies CharacterListItem;
        })
      );

      setCharacters(mappedItems);
    } catch (error) {
      console.error("CharactersScreen loadCharacters failed", error);
      setErrorMessage(toUserFacingErrorMessage(error));
    } finally {
      setIsLoadingList(false);
    }
  }, [db, dbReady]);

  const loadPersonDetail = useCallback(
    async (personId: string, isPrimaryUser: boolean): Promise<CharacterDetail | null> => {
      if (!dbReady || !db) {
        return null;
      }

      await ensureRunAgentTables(db);

      const personRow = await db.getFirstAsync<PrimaryPersonRow>(
        `
          SELECT
            id,
            display_name,
            summary,
            last_conversation_at,
            conversation_count,
            created_at,
            updated_at,
            is_primary_user
          FROM people
          WHERE id = ?
          LIMIT 1
        `,
        [personId]
      );

      if (!personRow) {
        return null;
      }

      const factRows = await db.getAllAsync<{ content: string }>(
        `
          SELECT content
          FROM person_memories
          WHERE person_id = ? AND memory_type = 'fact'
          ORDER BY created_at DESC
          LIMIT 12
        `,
        [personId]
      );
      const followUpRows = await db.getAllAsync<{ content: string }>(
        `
          SELECT content
          FROM person_memories
          WHERE person_id = ? AND memory_type = 'follow_up'
          ORDER BY created_at DESC
          LIMIT 8
        `,
        [personId]
      );
      const signalRows = await db.getAllAsync<MemoryRow>(
        `
          SELECT content, created_at, source_session_id
          FROM person_memories
          WHERE person_id = ? AND memory_type = 'relationship_signal'
          ORDER BY created_at DESC
          LIMIT 8
        `,
        [personId]
      );
      const speakerProfileRows = await db.getAllAsync<SpeakerProfileRow>(
        `
          SELECT sample_count, updated_at
          FROM speaker_profiles
          WHERE person_id = ?
          ORDER BY updated_at DESC
        `,
        [personId]
      );

      const relationshipSignals = parseRelationshipSignals(signalRows);
      const averageAffinity = getAverageAffinity(relationshipSignals);
      const conversationCount = personRow.conversation_count ?? 0;

      return {
        id: personRow.id,
        displayName: personRow.display_name,
        summary: personRow.summary,
        lastConversationAt: personRow.last_conversation_at,
        conversationCount,
        closeness: getClosenessLabel(averageAffinity, conversationCount, isPrimaryUser),
        frequency: getFrequencyLabel(conversationCount, isPrimaryUser),
        averageAffinity,
        facts: factRows.map((row) => row.content.trim()).filter((row) => row.length > 0),
        followUps: followUpRows.map((row) => row.content.trim()).filter((row) => row.length > 0),
        relationshipSignals,
        speakerSampleCount: speakerProfileRows.reduce((sum, row) => sum + (row.sample_count ?? 0), 0),
        speakerProfileUpdatedAt: speakerProfileRows[0]?.updated_at ?? null,
        createdAt: personRow.created_at,
        updatedAt: personRow.updated_at,
        isPrimaryUser,
      };
    },
    [db, dbReady]
  );

  useEffect(() => {
    if (!isActive) {
      setView({ type: "list" });
      setSelectedDetail(null);
      return;
    }

    void loadCharacters();
  }, [isActive, loadCharacters, refreshToken]);

  useEffect(() => {
    if (!isActive) {
      return;
    }

    const loadDetail = async () => {
      if (view.type === "list") {
        setSelectedDetail(null);
        return;
      }

      setIsLoadingDetail(true);
      setErrorMessage(null);

      try {
        if (view.type === "self") {
          if (primaryPersonId) {
            const detail = await loadPersonDetail(primaryPersonId, true);
            if (detail) {
              setSelectedDetail(detail);
            } else {
              setSelectedDetail({
                id: null,
                displayName: primaryUserRecord?.displayName?.trim() || primaryUserName,
                summary: null,
                lastConversationAt: null,
                conversationCount: 0,
                closeness: "self",
                frequency: "self",
                averageAffinity: null,
                facts: [],
                followUps: [],
                relationshipSignals: [],
                speakerSampleCount: primaryUserRecord?.embeddingLength ? 1 : 0,
                speakerProfileUpdatedAt: primaryUserRecord?.createdAt ?? null,
                createdAt: primaryUserRecord?.createdAt ?? null,
                updatedAt: primaryUserRecord?.createdAt ?? null,
                isPrimaryUser: true,
              });
            }
          } else {
            setSelectedDetail({
              id: null,
              displayName: primaryUserRecord?.displayName?.trim() || primaryUserName,
              summary: null,
              lastConversationAt: null,
              conversationCount: 0,
              closeness: "self",
              frequency: "self",
              averageAffinity: null,
              facts: [],
              followUps: [],
              relationshipSignals: [],
              speakerSampleCount: primaryUserRecord?.embeddingLength ? 1 : 0,
              speakerProfileUpdatedAt: primaryUserRecord?.createdAt ?? null,
              createdAt: primaryUserRecord?.createdAt ?? null,
              updatedAt: primaryUserRecord?.createdAt ?? null,
              isPrimaryUser: true,
            });
          }
          return;
        }

        const detail = await loadPersonDetail(view.personId, false);
        if (!detail) {
          setErrorMessage("That profile is not available right now.");
          setView({ type: "list" });
          return;
        }
        setSelectedDetail(detail);
      } catch (error) {
        console.error("CharactersScreen loadDetail failed", error);
        setErrorMessage(toUserFacingErrorMessage(error));
      } finally {
        setIsLoadingDetail(false);
      }
    };

    void loadDetail();
  }, [isActive, loadPersonDetail, primaryPersonId, primaryUserName, primaryUserRecord, view]);

  const headerTitle = useMemo(() => getDetailTitle(view, primaryUserName), [primaryUserName, view]);

  const renderedCharacterCount = Math.min(charactersCount, MAX_CHARACTERS);
  const isShowingTrimmedList = charactersCount > MAX_CHARACTERS;

  if (!dbReady || !db) {
    return (
      <View style={styles.scene}>
        <View style={styles.centerCard}>
          <Text style={styles.centerTitle}>Loading characters...</Text>
          <Text style={styles.centerBody}>Please wait a moment.</Text>
        </View>
      </View>
    );
  }

  return (
    <View style={styles.scene}>
      <ScrollView contentContainerStyle={styles.shell} showsVerticalScrollIndicator={false}>
        <View style={styles.heroCard}>
          <Text style={styles.heroEyebrow}>CHARACTERS OF YOUR LIFE</Text>
          <Text style={styles.heroTitle}>{headerTitle}</Text>
          <Text style={styles.heroBody}>
            {view.type === "list" ? "People JARVIS knows. Up to 25 saved on this device." : "Saved profile and memory."}
          </Text>
          {view.type !== "list" ? (
            <Pressable style={styles.backPill} onPress={() => setView({ type: "list" })}>
              <Text style={styles.backPillLabel}>Back</Text>
            </Pressable>
          ) : (
            <View style={styles.heroPills}>
              <Text style={styles.heroPill}>{`${renderedCharacterCount}/${MAX_CHARACTERS} tracked`}</Text>
              <Text style={styles.heroPill}>{isShowingTrimmedList ? "Showing first 25" : "Private"}</Text>
            </View>
          )}
        </View>

        {errorMessage ? (
          <View style={styles.errorCard}>
            <Text style={styles.errorLabel}>Unavailable</Text>
            <Text style={styles.errorBody}>{errorMessage}</Text>
          </View>
        ) : null}

        {view.type === "list" ? (
          <>
            <Pressable style={styles.selfCard} onPress={() => setView({ type: "self" })}>
              <View style={styles.selfCardRow}>
                <View style={styles.selfAvatar}>
                  <Text style={styles.selfAvatarLabel}>ME</Text>
                </View>
                <View style={styles.selfCopy}>
                  <Text style={styles.selfTitle}>{primaryUserRecord?.displayName?.trim() || primaryUserName}</Text>
                  <Text style={styles.selfBody}>Your profile</Text>
                </View>
              </View>
              <View style={styles.selfMetaRow}>
                <Text style={styles.metaPill}>You</Text>
                <Text style={styles.metaPill}>
                  {primaryUserRecord?.embeddingLength ? `${primaryUserRecord.embeddingLength}-dim voiceprint` : "Voiceprint pending"}
                </Text>
              </View>
            </Pressable>

            <View style={styles.sectionHeader}>
              <Text style={styles.sectionEyebrow}>Detected Characters</Text>
              <Text style={styles.sectionTitle}>People JARVIS has already met</Text>
              <Text style={styles.sectionBody}>{`Maximum ${MAX_CHARACTERS} people.`}</Text>
            </View>

            {isLoadingList ? (
              <View style={styles.centerCard}>
                <Text style={styles.centerTitle}>Loading...</Text>
              </View>
            ) : characters.length === 0 ? (
              <View style={styles.emptyCard}>
                <Text style={styles.emptyTitle}>No people yet</Text>
                <Text style={styles.emptyBody}>People will appear here after reviewed conversations.</Text>
              </View>
            ) : (
              characters.map((character) => (
                <Pressable
                  key={character.id}
                  style={styles.characterCard}
                  onPress={() => setView({ type: "person", personId: character.id })}
                >
                  <View style={styles.characterTopRow}>
                    <View style={styles.characterHeading}>
                      <Text style={styles.characterName}>{character.displayName}</Text>
                      <Text style={styles.characterLastSeen}>{formatTimestamp(character.lastConversationAt)}</Text>
                    </View>
                    <Text style={styles.characterArrow}>→</Text>
                  </View>

                  <View style={styles.characterPills}>
                    <Text style={styles.metaPill}>{`Frequency: ${character.frequency}`}</Text>
                    <Text style={styles.metaPill}>{`Closeness: ${character.closeness}`}</Text>
                    <Text style={styles.metaPill}>{formatRelativeConversationCount(character.conversationCount)}</Text>
                  </View>

                  <Text style={styles.characterSummary}>
                    {character.summary?.trim() || "No summary yet."}
                  </Text>

                  <View style={styles.characterFooter}>
                    <Text style={styles.characterFooterText}>{`${character.factCount} facts`}</Text>
                    <Text style={styles.characterFooterText}>{`${character.followUpCount} follow-ups`}</Text>
                    <Text style={styles.characterFooterText}>
                      {character.topicPreview.length > 0 ? character.topicPreview.join(" • ") : "No topics yet"}
                    </Text>
                  </View>
                </Pressable>
              ))
            )}
          </>
        ) : isLoadingDetail || !selectedDetail ? (
          <View style={styles.centerCard}>
            <Text style={styles.centerTitle}>Loading profile...</Text>
          </View>
        ) : (
          <>
            <View style={styles.detailHeroCard}>
              <Text style={styles.detailEyebrow}>{selectedDetail.isPrimaryUser ? "SELF INFO" : "CHARACTER PROFILE"}</Text>
              <Text style={styles.detailTitle}>{selectedDetail.displayName}</Text>
              {selectedDetail.summary?.trim() ? (
                <Text style={styles.detailBody}>{selectedDetail.summary.trim()}</Text>
              ) : null}
              <View style={styles.detailPills}>
                <Text style={styles.metaPill}>{`Frequency: ${selectedDetail.frequency}`}</Text>
                <Text style={styles.metaPill}>{`Closeness: ${selectedDetail.closeness}`}</Text>
                <Text style={styles.metaPill}>{formatRelativeConversationCount(selectedDetail.conversationCount)}</Text>
              </View>
            </View>

            <View style={styles.infoCard}>
              <Text style={styles.infoTitle}>Profile Snapshot</Text>
              <Text style={styles.infoBody}>{`Last conversation: ${formatTimestamp(selectedDetail.lastConversationAt)}`}</Text>
              <Text style={styles.infoBody}>{`Profile created: ${formatTimestamp(selectedDetail.createdAt)}`}</Text>
              <Text style={styles.infoBody}>{`Last updated: ${formatTimestamp(selectedDetail.updatedAt)}`}</Text>
              <Text style={styles.infoBody}>{`Speaker samples stored: ${selectedDetail.speakerSampleCount}`}</Text>
              <Text style={styles.infoBody}>
                {`Speaker profile updated: ${formatTimestamp(selectedDetail.speakerProfileUpdatedAt)}`}
              </Text>
              <Text style={styles.infoBody}>
                {selectedDetail.averageAffinity != null
                  ? `Average affinity: ${selectedDetail.averageAffinity.toFixed(1)} / 5`
                  : "Average affinity: not enough relationship signals yet"}
              </Text>
            </View>

            {selectedDetail.isPrimaryUser ? (
              <View style={styles.infoCard}>
                <Text style={styles.infoTitle}>Voice Profile</Text>
                <Text style={styles.infoBody}>
                  {`Voiceprint: ${primaryUserRecord?.embeddingLength ? "ready" : "not created"}`}
                </Text>
                <Text style={styles.infoBody}>
                  {`Embedding: ${primaryUserRecord?.embeddingLength || 0} dimensions`}
                </Text>
                <Text style={styles.infoBody}>
                  {`Recorded: ${formatTimestamp(primaryUserRecord?.createdAt ?? null)}`}
                </Text>
                <Text style={styles.infoBody}>
                  {`Duration: ${formatDuration(primaryUserRecord?.durationSeconds ?? null)}`}
                </Text>
                <Text style={styles.infoBody}>
                  {`Status: ${primaryUserRecord?.processingStatus ?? "Not available"}`}
                </Text>
              </View>
            ) : null}

            {selectedDetail.facts.length > 0 ? (
              <View style={styles.infoCard}>
                <Text style={styles.infoTitle}>Facts</Text>
                {selectedDetail.facts.map((fact, index) => (
                  <Text key={`${fact}-${index}`} style={styles.bulletItem}>{`\u2022 ${fact}`}</Text>
                ))}
              </View>
            ) : null}

            {selectedDetail.followUps.length > 0 ? (
              <View style={styles.infoCard}>
                <Text style={styles.infoTitle}>Follow-ups</Text>
                {selectedDetail.followUps.map((followUp, index) => (
                  <Text key={`${followUp}-${index}`} style={styles.bulletItem}>{`\u2022 ${followUp}`}</Text>
                ))}
              </View>
            ) : null}

            {selectedDetail.relationshipSignals.length > 0 ? (
              <View style={styles.infoCard}>
                <Text style={styles.infoTitle}>Signals</Text>
                {selectedDetail.relationshipSignals.map((signal, index) => (
                  <View key={`${signal.createdAt}-${index}`} style={styles.signalRow}>
                    <Text style={styles.signalTitle}>{`Signal ${index + 1}`}</Text>
                    <Text style={styles.signalBody}>{`Recorded: ${formatTimestamp(signal.createdAt)}`}</Text>
                    <Text style={styles.signalBody}>{`Tone: ${signal.tone ?? "unknown"}`}</Text>
                    <Text style={styles.signalBody}>
                      {`Affinity: ${signal.affinity != null ? `${signal.affinity}/5` : "not available"}`}
                    </Text>
                    <Text style={styles.signalBody}>
                      {`Topics: ${signal.topics.length > 0 ? signal.topics.join(", ") : "none"}`}
                    </Text>
                  </View>
                ))}
              </View>
            ) : null}
          </>
        )}
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  scene: {
    flex: 1,
  },
  shell: {
    paddingTop: 112,
    paddingHorizontal: 24,
    paddingBottom: 120,
    gap: 18,
  },
  heroCard: {
    borderRadius: 28,
    backgroundColor: "rgba(8, 20, 33, 0.95)",
    borderWidth: 1,
    borderColor: "#203A52",
    padding: 20,
    gap: 10,
  },
  heroEyebrow: {
    color: "#7DD3FC",
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.8,
    textTransform: "uppercase",
  },
  heroTitle: {
    color: "#F8FAFC",
    fontSize: 28,
    fontWeight: "800",
    lineHeight: 34,
  },
  heroBody: {
    color: "#CBD5E1",
    fontSize: 15,
    lineHeight: 22,
  },
  heroPills: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
    marginTop: 4,
  },
  heroPill: {
    borderRadius: 999,
    backgroundColor: "#10263A",
    color: "#CFFAFE",
    fontSize: 12,
    fontWeight: "700",
    overflow: "hidden",
    paddingHorizontal: 11,
    paddingVertical: 7,
  },
  backPill: {
    alignSelf: "flex-start",
    borderRadius: 999,
    backgroundColor: "#38BDF8",
    paddingHorizontal: 14,
    paddingVertical: 10,
    marginTop: 4,
  },
  backPillLabel: {
    color: "#082F49",
    fontSize: 13,
    fontWeight: "800",
  },
  errorCard: {
    borderRadius: 20,
    backgroundColor: "rgba(69, 10, 10, 0.95)",
    borderWidth: 1,
    borderColor: "#7F1D1D",
    padding: 18,
    gap: 6,
  },
  errorLabel: {
    color: "#FECACA",
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.4,
    textTransform: "uppercase",
  },
  errorBody: {
    color: "#FEE2E2",
    fontSize: 14,
    lineHeight: 21,
  },
  selfCard: {
    borderRadius: 24,
    backgroundColor: "rgba(13, 35, 39, 0.96)",
    borderWidth: 1,
    borderColor: "#1B4B4A",
    padding: 18,
    gap: 14,
  },
  selfCardRow: {
    flexDirection: "row",
    alignItems: "flex-start",
    gap: 14,
  },
  selfAvatar: {
    width: 54,
    height: 54,
    borderRadius: 999,
    backgroundColor: "#0F766E",
    alignItems: "center",
    justifyContent: "center",
  },
  selfAvatarLabel: {
    color: "#E6FFFB",
    fontSize: 15,
    fontWeight: "900",
    letterSpacing: 1,
  },
  selfCopy: {
    flex: 1,
    gap: 6,
  },
  selfTitle: {
    color: "#ECFDF5",
    fontSize: 20,
    fontWeight: "800",
  },
  selfBody: {
    color: "#D1FAE5",
    fontSize: 14,
    lineHeight: 21,
  },
  selfMetaRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
  },
  metaPill: {
    borderRadius: 999,
    backgroundColor: "#10263A",
    color: "#CFFAFE",
    fontSize: 12,
    fontWeight: "700",
    overflow: "hidden",
    paddingHorizontal: 11,
    paddingVertical: 7,
  },
  sectionHeader: {
    gap: 6,
    marginTop: 4,
  },
  sectionEyebrow: {
    color: "#67E8F9",
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.6,
    textTransform: "uppercase",
  },
  sectionTitle: {
    color: "#F8FAFC",
    fontSize: 24,
    fontWeight: "800",
    lineHeight: 29,
  },
  sectionBody: {
    color: "#CBD5E1",
    fontSize: 14,
    lineHeight: 21,
  },
  centerCard: {
    borderRadius: 24,
    backgroundColor: "rgba(8, 20, 33, 0.94)",
    borderWidth: 1,
    borderColor: "#203A52",
    padding: 20,
    gap: 10,
  },
  centerTitle: {
    color: "#F8FAFC",
    fontSize: 19,
    fontWeight: "800",
  },
  centerBody: {
    color: "#CBD5E1",
    fontSize: 14,
    lineHeight: 21,
  },
  emptyCard: {
    borderRadius: 24,
    backgroundColor: "rgba(8, 20, 33, 0.94)",
    borderWidth: 1,
    borderColor: "#203A52",
    padding: 20,
    gap: 10,
  },
  emptyTitle: {
    color: "#F8FAFC",
    fontSize: 20,
    fontWeight: "800",
  },
  emptyBody: {
    color: "#CBD5E1",
    fontSize: 14,
    lineHeight: 21,
  },
  characterCard: {
    borderRadius: 22,
    backgroundColor: "rgba(8, 20, 33, 0.94)",
    borderWidth: 1,
    borderColor: "#203A52",
    padding: 18,
    gap: 12,
  },
  characterTopRow: {
    flexDirection: "row",
    alignItems: "flex-start",
    justifyContent: "space-between",
    gap: 12,
  },
  characterHeading: {
    flex: 1,
    gap: 4,
  },
  characterName: {
    color: "#F8FAFC",
    fontSize: 20,
    fontWeight: "800",
  },
  characterLastSeen: {
    color: "#94A3B8",
    fontSize: 13,
    fontWeight: "600",
  },
  characterArrow: {
    color: "#7DD3FC",
    fontSize: 22,
    fontWeight: "900",
  },
  characterPills: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
  },
  characterSummary: {
    color: "#CBD5E1",
    fontSize: 14,
    lineHeight: 21,
  },
  characterFooter: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 12,
  },
  characterFooterText: {
    color: "#67E8F9",
    fontSize: 12,
    fontWeight: "700",
  },
  detailHeroCard: {
    borderRadius: 26,
    backgroundColor: "rgba(8, 20, 33, 0.96)",
    borderWidth: 1,
    borderColor: "#203A52",
    padding: 20,
    gap: 10,
  },
  detailEyebrow: {
    color: "#7DD3FC",
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.8,
    textTransform: "uppercase",
  },
  detailTitle: {
    color: "#F8FAFC",
    fontSize: 30,
    fontWeight: "800",
    lineHeight: 35,
  },
  detailBody: {
    color: "#CBD5E1",
    fontSize: 15,
    lineHeight: 23,
  },
  detailPills: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
    marginTop: 2,
  },
  infoCard: {
    borderRadius: 22,
    backgroundColor: "rgba(8, 20, 33, 0.94)",
    borderWidth: 1,
    borderColor: "#203A52",
    padding: 18,
    gap: 10,
  },
  infoTitle: {
    color: "#F8FAFC",
    fontSize: 19,
    fontWeight: "800",
  },
  infoBody: {
    color: "#CBD5E1",
    fontSize: 14,
    lineHeight: 21,
  },
  bulletItem: {
    color: "#E2E8F0",
    fontSize: 14,
    lineHeight: 22,
  },
  placeholderBody: {
    color: "#94A3B8",
    fontSize: 14,
    lineHeight: 21,
  },
  signalRow: {
    borderRadius: 16,
    backgroundColor: "#0B1B2C",
    borderWidth: 1,
    borderColor: "#1F3448",
    padding: 14,
    gap: 4,
  },
  signalTitle: {
    color: "#E0F2FE",
    fontSize: 14,
    fontWeight: "800",
  },
  signalBody: {
    color: "#CBD5E1",
    fontSize: 13,
    lineHeight: 20,
  },
});
