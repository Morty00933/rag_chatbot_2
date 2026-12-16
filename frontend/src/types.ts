export type Reference = {
  document_id: number;
  filename: string;
  score: number;
  chunk_ord: number;
  preview: string;
  context?: string;
  passage?: string;
};

export type ChatResponse = {
  answer: string;
  references: Reference[];
};

export type SourceDocument = {
  filename: string;
  chunks: number;
};

export type ChatEntry = ChatResponse & {
  question: string;
  id: string;
};

export type Client = {
  ask(question: string): Promise<ChatResponse>;
  documents(): Promise<SourceDocument[]>;
  upload(file: File, progress: (percent: number) => void): Promise<SourceDocument>;
};
