import { pool } from "./db";
import { hashPassword } from "./auth";

export interface UserRow {
  id: string;
  email: string;
  full_name: string;
  role: "admin" | "agent";
  is_active: boolean;
  created_at: Date;
  last_login_at: Date | null;
}

export async function listUsers(): Promise<UserRow[]> {
  const result = await pool.query<UserRow>(
    `select id, email, full_name, role, is_active, created_at, last_login_at from users order by created_at`
  );
  return result.rows;
}

export async function createUser(input: { email: string; fullName: string; password: string; role: "admin" | "agent" }): Promise<void> {
  const passwordHash = await hashPassword(input.password);
  await pool.query(`insert into users (email, full_name, password_hash, role) values ($1, $2, $3, $4)`, [
    input.email,
    input.fullName,
    passwordHash,
    input.role,
  ]);
}

export async function setUserActive(userId: string, isActive: boolean): Promise<void> {
  await pool.query(`update users set is_active = $2 where id = $1`, [userId, isActive]);
  if (!isActive) {
    // Deactivating a user should also kill any session they're currently using.
    await pool.query(`delete from sessions where user_id = $1`, [userId]);
  }
}

export async function setUserRole(userId: string, role: "admin" | "agent"): Promise<void> {
  await pool.query(`update users set role = $2 where id = $1`, [userId, role]);
}
