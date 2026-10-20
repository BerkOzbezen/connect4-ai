// M8.6: an anonymous, browser-generated id attached to games.jsonl records
// so a player's games can be grouped without storing any personal data (no
// IP address, no account, nothing server-assigned) -- generated once with
// crypto.randomUUID() and kept in localStorage so it's stable across games
// in the same browser but tells the server nothing about who the player is.
const STORAGE_KEY = "c4_demo_client_id";

export function getClientId() {
  try {
    let id = localStorage.getItem(STORAGE_KEY);
    if (!id) {
      id = crypto.randomUUID();
      localStorage.setItem(STORAGE_KEY, id);
    }
    return id;
  } catch {
    return null; // localStorage unavailable (e.g. private mode) -- log without one
  }
}
